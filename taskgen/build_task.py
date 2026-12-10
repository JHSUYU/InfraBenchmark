"""Build the Harbor task directory from a real recorded run.

usage: build_task.py [--run runs/v4] [--out tasks/silent-divergence] [--no-disguise]

Inputs (all produced by real GPU runs, see repro/ and tracer/):
    RUN/buggy_plain/train.log                log of "run A" (no recorder)
    RUN/buggy_traced/train.log               log of "run B" (recorder attached)
    RUN/buggy_traced/trace/rankN.trace.json  internal trace of run B (tracer/join.py)
    RUN/buggy_traced/loaded_modules.json     which library modules the run loaded
    the deepspeed package installed in .venv (0.14.2)

What the agent gets is derived mechanically:
    trace/rankN.jsonl   the internal trace with its first part cut off (each rank at a different point
                        inside training step CUT_STEP), without the step markers, and with ONLY these
                        fields kept: seq, type, name, stream, event, t_us, t_submit_us, t_start_us,
                        t_end_us, kernels -> no buffer ids, no memory ranges, no code locations, no
                        parameter names. seq and times are renumbered to start at 0.
    src/<library>/      the .py files of the library modules that the run loaded, with the library's
                        name, file names and distinctive identifiers replaced (taskgen/disguise.py), so
                        that the library cannot be recognised by name
    src/train.py        repro/train.py with the recorder blocks cut out and the same replacements
    logs                the two rank-0 logs with the same replacements (only names change, no numbers)

Gold (tests/gold.json) is computed by tracer/replay.py from the internal trace, for every rank and every
training step that is completely in the given trace:
    handed_over  per rank, step, tensor: "intact" | "corrupted" | "unknown"
    applied      per step, tensor:       "correct" | "wrong"    | "unknown"
The task asks only for a short list of these entries (environment/data/questions.json, chosen by
choose_questions(): N_GRADED graded ones, half of each value, from every rank and every complete step, plus a
few that the recording does not decide). An entry is graded only if
  (1) it gets the same definite state when two unordered operations are called "simultaneous" within
      0, 50 and 500 microseconds (so it does not depend on where exactly one draws that line), and
  (2) it does not depend on which of a module's two parameters gets its gradient first, as far as the
      trace given to the agent cannot tell (see undecidable_orders()).

Last step of the build: the reference solution, which reads only what the agent gets, is run for all
three gaps and compared with tracer/replay.py entry by entry.
"""
import argparse
import importlib.util
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "tracer"))
sys.path.insert(0, os.path.join(ROOT, "taskgen"))
from replay import applied as applied_replay, classify as classify_replay, partition_slices, replay_rank  # noqa: E402

STATIC = os.path.join(ROOT, "taskgen", "static")
CUT_STEP = 1  # the given trace starts inside this training step
CUT_AFTER_HANDOFF = (5, 17, 11, 24)  # per rank: the file starts right after this bucket hand-off of CUT_STEP
GAPS_US = (0.0, 50.0, 500.0)
# The questions: per rank PER_RANK graded handed_over entries of each of the two definite values and
# UNDECIDED_PER_RANK undecided ones; APPLIED_EACH graded applied entries of each value and
# APPLIED_UNDECIDED undecided ones.  4 * 2 * 5 + 2 * 5 = 50 graded entries.
PER_RANK, UNDECIDED_PER_RANK, APPLIED_EACH, APPLIED_UNDECIDED, QUESTION_SEED = 5, 1, 5, 2, 4
H_STATES = ("intact", "corrupted", "unknown")
A_STATES = ("correct", "wrong", "unknown")
KEEP = {
    "op": ("seq", "type", "name", "stream", "t_submit_us", "t_start_us", "t_end_us", "kernels"),
    "event_record": ("seq", "type", "event", "stream", "t_us"),
    "event_wait": ("seq", "type", "event", "stream", "t_us"),
    "sync_stream": ("seq", "type", "stream", "t_us"),
    "sync_device": ("seq", "type", "t_us"),
    "sync_event": ("seq", "type", "event", "t_us"),
}
TIME_KEYS = ("t_us", "t_submit_us", "t_start_us", "t_end_us")
# The accepted source location, in the library's real names (translated by the disguise map below).
#   average_tensor  - makes the reduction stream wait for the compute stream but never the other way
#                     round (this is where upstream put its fix).
#   reduce_independent_p_g_buckets_and_remove_grads
#                   - switches to the other gradient buffer and writes new gradients into it without
#                     waiting for the reduction that still uses it.
#   reduce_ipg_grads - issues the reduction of the current buffer and returns without making the caller
#                     wait for the previous one.
SOURCE_FILE = "deepspeed/runtime/zero/stage_1_and_2.py"
FUNCTIONS = ("average_tensor", "reduce_independent_p_g_buckets_and_remove_grads", "reduce_ipg_grads")
BUFFER = "ipg_buffer"
# Strings that must not appear anywhere in what the agent sees.
FORBIDDEN = [os.environ.get("USER", "\0"), "/u/", "/home/", "site-packages", "affogato", "lynx", "cheetah", "jaguar"]
# The instruction must describe the symptom only.
INSTRUCTION_MUST_NOT_MATCH = (r"\brac(e|es|y|ing)\b", r"synchroni", r"wait_stream", r"ipg_", r"\bunordered\b",
                              r"overlap", r"\bstream", r"overwr", r"\bstale\b", r"in.place", r"bucket")


def strip_recorder_blocks(text):
    out, skip = [], False
    for line in text.splitlines(keepends=True):
        if "# >>> recorder" in line:
            skip = True
            continue
        if "# <<< recorder" in line:
            skip = False
            continue
        if not skip:
            out.append(line)
    text = "".join(out)
    assert "recorder" not in text and "trace" not in text.lower(), "recorder code left in train.py"
    return text.replace("import os\nimport sys\n", "import os\n")


def accepted_answers(states_per_gap, all_states):
    if len(set(states_per_gap)) != 1 or states_per_gap[0] == "unknown":
        return list(all_states)  # not graded
    return [states_per_gap[0]]


def choose_questions(acc_h, acc_a, names, world, steps):
    """acc_h[(rank, step, name)] / acc_a[(step, name)] = accepted values (one = graded, three = undecided).
    Deterministic. A graded entry is only eligible if its tensor is not the same in every graded entry of
    its table (a tensor that is always intact tells nothing), and the picks are spread over the steps and
    over different tensors."""
    rng = random.Random(QUESTION_SEED)

    def varying(acc):
        seen = {}
        for key, a in acc.items():
            if len(a) == 1:
                seen.setdefault(key[-1], set()).add(a[0])
        return {n for n, v in seen.items() if len(v) == 2}

    def pick(pool, k, used_steps, used_names):
        """k keys from pool, each time one whose step and tensor have been used least so far"""
        pool = sorted(pool)
        rng.shuffle(pool)
        out = []
        for _ in range(k):
            assert pool, "not enough entries to choose from"
            best = min(pool, key=lambda key: (used_steps.get(key[-2], 0), used_names.get(key[-1], 0)))
            pool.remove(best)
            out.append(best)
            used_steps[best[-2]] = used_steps.get(best[-2], 0) + 1
            used_names[best[-1]] = used_names.get(best[-1], 0) + 1
        return out

    var_h, var_a = varying(acc_h), varying(acc_a)
    q_h, q_a, used_names = [], [], {}
    for r in range(world):
        used_steps = {}
        for state in ("intact", "corrupted"):
            q_h += pick([k for k, a in acc_h.items() if k[0] == r and a == [state] and k[2] in var_h], PER_RANK,
                        used_steps, used_names)
        q_h += pick([k for k, a in acc_h.items() if k[0] == r and len(a) == 3], UNDECIDED_PER_RANK, used_steps,
                    used_names)
    used_steps, used_names = {}, {}
    for state in ("correct", "wrong"):
        q_a += pick([k for k, a in acc_a.items() if a == [state] and k[1] in var_a], APPLIED_EACH, used_steps,
                    used_names)
    q_a += pick([k for k, a in acc_a.items() if len(a) == 3], APPLIED_UNDECIDED, used_steps, used_names)
    rng.shuffle(q_h)
    rng.shuffle(q_a)
    return q_h, q_a


def load_solver(task_dir, data_dir):
    os.environ["APP_DIR"] = data_dir
    spec = importlib.util.spec_from_file_location("solve", os.path.join(task_dir, "solution", "solve.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def undecidable_orders(solver, steps):
    """Parameter orders that differ from the real one in which of a module's two parameters gets its
    gradient first (all Linear layers / all LayerNorms / the attention input projection), and that the
    trace given to the agent does NOT rule out (the number of gradient copies per bucket and the
    operations of every reduction still match). -> [(switches, handed, applied)]"""
    out = []
    for flags in itertools.product((True, False), repeat=3):
        if all(flags):
            continue
        kw = dict(zip(("linear_bias_first", "norm_weight_first", "in_proj_bias_first"), flags))
        try:
            handed, applied = solver.solve(order=solver.backward_order(**kw))
        except AssertionError:
            continue  # the trace contradicts this order
        if sorted(applied) != steps:
            continue  # with this order the number of buckets per step does not fit the trace
        out.append((kw, handed, applied))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v4"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tasks", "silent-divergence"))
    ap.add_argument("--no-disguise", action="store_true", help="development only: keep the library's real names")
    args = ap.parse_args()
    out = args.out
    if os.path.exists(out):
        shutil.rmtree(out)
    data = os.path.join(out, "environment", "data")
    for d in ("logs", "trace", "src"):
        os.makedirs(os.path.join(data, d))
    os.makedirs(os.path.join(out, "solution"))
    os.makedirs(os.path.join(out, "tests"))

    # ---- source of the library (renamed) and the renaming function for everything else
    pkg = os.path.dirname(importlib.util.find_spec("deepspeed").origin)  # located without importing it
    modules = os.path.join(args.run, "buggy_traced", "loaded_modules.json")
    if args.no_disguise:
        rename, rename_path, find_leaks = (lambda t: t), (lambda p: p), (lambda t: [])
        shutil.copytree(pkg, os.path.join(data, "src", "deepspeed"),
                        ignore=lambda d, names: [n for n in names if not (n.endswith(".py") or os.path.isdir(
                            os.path.join(d, n))) or n in ("__pycache__", "git_version_info_installed.py")])
    else:
        import disguise
        tmp = os.path.join(out, ".disguise_tmp")
        os.makedirs(tmp)
        # the file with the version and git hash of the installed package is never shipped
        loaded = [m for m in json.load(open(modules)) if not m.endswith(".git_version_info_installed")]
        json.dump(loaded, open(os.path.join(tmp, "modules.json"), "w"))
        subprocess.run([sys.executable, "-B", os.path.join(ROOT, "taskgen", "disguise.py"), "--src", pkg, "--out", tmp,
                        "--modules", os.path.join(tmp, "modules.json")], check=True)
        the_map = disguise.load_map(os.path.join(tmp, "rename_map.json"))
        rename = lambda t: disguise.apply_text(t, the_map)  # noqa: E731
        rename_path = lambda p: disguise.apply_path(p, the_map)  # noqa: E731
        find_leaks = disguise.find_leaks
        for name in os.listdir(tmp):
            if os.path.isdir(os.path.join(tmp, name)):
                shutil.move(os.path.join(tmp, name), os.path.join(data, "src", name))
        shutil.rmtree(tmp)
        # kept with the task, outside what the agent sees
        open(os.path.join(out, "NOTICE_upstream.txt"), "w").write(disguise.upstream_notice())
    n_py = sum(fn.endswith(".py") for _, _, fns in os.walk(os.path.join(data, "src")) for fn in fns)
    train = strip_recorder_blocks(open(os.path.join(ROOT, "repro", "train.py")).read())
    open(os.path.join(data, "src", "train.py"), "w").write(rename(train))
    shutil.copy2(os.path.join(ROOT, "repro", "model.py"), os.path.join(data, "src", "model.py"))

    # ---- logs (rank 0 logs of the two real runs of the same command; only names are replaced)
    cfg = []
    for src, dst in (("buggy_plain", "run_a.log"), ("buggy_traced", "run_b.log")):
        text = open(os.path.join(args.run, src, "train.log")).read()
        cfg.append(text.splitlines()[0])
        new = rename(text)
        assert re.sub(r"[A-Za-z_]+", "", new) == re.sub(r"[A-Za-z_]+", "", text), "renaming changed a number"
        open(os.path.join(data, "logs", dst), "w").write(new)
    assert cfg[0] == cfg[1], "the two runs must have the same configuration line"
    world = int(re.search(r"world_size=(\d+)", cfg[0]).group(1))

    # ---- traces (first part cut off, step markers and internal fields removed) and the replay
    sys.path.insert(0, os.path.join(ROOT, "repro"))
    from model import TinyLM  # only for names and sizes, in model.parameters() order
    order_sizes = [(n, p.numel()) for n, p in TinyLM().named_parameters()]
    names = [n for n, _ in order_sizes]
    slices = partition_slices(order_sizes, world)
    reps, stats, foreign = {g: {} for g in GAPS_US}, {}, {}
    for rank in range(world):
        t = json.load(open(os.path.join(args.run, "buggy_traced", "trace", f"rank{rank}.trace.json")))
        records = t["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        for g in GAPS_US:
            reps[g][rank] = replay_rank(t, g)
            for rep in reps[g][rank].values():
                for k, v in rep["foreign_writers"].items():
                    foreign[k] = foreign.get(k, 0) + v
        # the cut: right after the CUT_AFTER_HANDOFF[rank]-th bucket hand-off (its aten::div_) of CUT_STEP
        begin = next(i for i, r in enumerate(records) if r["type"] == "step_begin" and r["step"] == CUT_STEP)
        divs = [i for i, r in enumerate(records) if i > begin and r["type"] == "op" and r["name"] == "aten::div_"
                and r["where"] and "average_tensor" in r["where"][0]]
        start = divs[CUT_AFTER_HANDOFF[rank]] + 1
        assert not any(r["type"] == "step_begin" for r in records[begin + 1:start + 1]), "cut is not inside CUT_STEP"
        kept = [r for r in records[start:] if r["type"] != "step_begin"]
        t0 = min(r[k] for r in kept for k in TIME_KEYS if k in r)
        with open(os.path.join(data, "trace", f"rank{rank}.jsonl"), "w") as f:
            for seq, r in enumerate(kept):
                o = {k: r[k] for k in KEEP[r["type"]]}
                o["seq"] = seq
                for k in TIME_KEYS:
                    if k in o:
                        o[k] = round(o[k] - t0, 1)
                f.write(json.dumps(o) + "\n")
        stats[rank] = {"records_total": len(records), "records_given": len(kept),
                       "starts_after_handoff": CUT_AFTER_HANDOFF[rank]}
    # Operations that have nothing to do with the reduction wrote memory that a reduction still used
    # (freed memory handed out again). The agent's files cannot show that, so such a run is not used.
    assert not foreign, f"unrelated operations wrote memory that a reduction still used: {foreign}"
    steps = sorted(s for s in reps[GAPS_US[0]][0] if s > CUT_STEP)
    assert all(sorted(s for s in reps[g][r] if s > CUT_STEP) == steps for g in GAPS_US for r in range(world))

    handed = {g: {r: {s: {n: x["state"] for n, x in classify_replay(reps[g][r][s]).items()} for s in steps}
                  for r in range(world)} for g in GAPS_US}
    applied = {g: {s: {n: x["state"] for n, x in applied_replay({r: reps[g][r][s] for r in range(world)},
                                                                slices).items()} for s in steps} for g in GAPS_US}

    # ---- static files
    for rel in ("task.toml", "environment/Dockerfile", "tests/test.sh", "tests/grade.py", "solution/solve.sh"):
        shutil.copy2(os.path.join(STATIC, rel), os.path.join(out, rel))
    fill = {"@NTENSORS@": len(names),
            "@NQUESTIONS@": world * (2 * PER_RANK + UNDECIDED_PER_RANK) + 2 * APPLIED_EACH + APPLIED_UNDECIDED}
    for src, dst in ((os.path.join(STATIC, "instruction.md"), os.path.join(out, "instruction.md")),
                     (os.path.join(STATIC, "trace_docs", "README.md"), os.path.join(data, "trace", "README.md")),
                     (os.path.join(STATIC, "solution", "solve.py"), os.path.join(out, "solution", "solve.py"))):
        text = open(src).read()
        for a, b in fill.items():
            text = text.replace(a, str(b))
        text = rename(text)
        assert not re.search(r"@[A-Z]+@", text), f"placeholder left in {dst}"
        open(dst, "w").write(text)
        shutil.copymode(src, dst)

    # ---- which entries depend on something the agent's trace cannot decide
    solver = load_solver(out, data)
    assert [n for n, _ in solver.model_parameters()] == names
    alternatives = undecidable_orders(solver, steps)
    ref_handed, ref_applied = solver.solve()
    order_dependent = {"handed_over": set(), "applied": set()}
    for _, h, a in alternatives:
        for r in range(world):
            for s in steps:
                order_dependent["handed_over"] |= {(r, s, n) for n in names if h[r][s][n] != ref_handed[r][s][n]}
        for s in steps:
            order_dependent["applied"] |= {(s, n) for n in names if a[s][n] != ref_applied[s][n]}

    acc_h = {(r, s, n): (list(H_STATES) if (r, s, n) in order_dependent["handed_over"] else
                         accepted_answers([handed[g][r][s][n] for g in GAPS_US], H_STATES))
             for r in range(world) for s in steps for n in names}
    acc_a = {(s, n): (list(A_STATES) if (s, n) in order_dependent["applied"] else
                      accepted_answers([applied[g][s][n] for g in GAPS_US], A_STATES))
             for s in steps for n in names}
    q_h, q_a = choose_questions(acc_h, acc_a, names, world, steps)
    questions = {"handed_over": [{"rank": r, "step": s, "tensor": n} for r, s, n in q_h],
                 "applied": [{"step": s, "tensor": n} for s, n in q_a]}
    assert len(q_h) + len(q_a) == fill["@NQUESTIONS@"]
    with open(os.path.join(data, "questions.json"), "w") as f:
        f.write("{\n" + ",\n".join(' "%s": [\n%s\n ]' % (k, ",\n".join("  " + json.dumps(q) for q in v))
                                    for k, v in questions.items()) + "\n}\n")
    assert json.load(open(os.path.join(data, "questions.json"))) == questions
    gold = {
        "source": {"source_file_suffix": rename_path(SOURCE_FILE), "functions": [rename(f) for f in FUNCTIONS],
                   "buffer": rename(BUFFER)},
        "handed_over": [{"rank": r, "step": s, "tensor": n, "accepted": acc_h[(r, s, n)]} for r, s, n in q_h],
        "applied": [{"step": s, "tensor": n, "accepted": acc_a[(s, n)]} for s, n in q_a],
        "complete_steps": steps,
        "produced_by": "taskgen/build_task.py from tracer/replay.py",
        "gaps_us": list(GAPS_US),
    }
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)
    # every entry the run has, for the task authors' tests only (taskgen/test_grader.py); not used by the grader
    json.dump({"handed_over": [{"rank": r, "step": s, "tensor": n, "accepted": a} for (r, s, n), a in acc_h.items()],
               "applied": [{"step": s, "tensor": n, "accepted": a} for (s, n), a in acc_a.items()]},
              open(os.path.join(out, "tests", "gold_all_entries.json"), "w"))

    # ---- checks on what the agent can see
    leaks = []
    for dirpath, _, filenames in os.walk(os.path.join(out, "environment")):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            text = open(p, errors="replace").read()
            in_library = os.sep + "src" + os.sep in p and fn not in ("train.py", "model.py")
            for s in FORBIDDEN:
                if s in text and not (in_library and s in ("/home/", "site-packages", "/u/")):
                    leaks.append((os.path.relpath(p, out), s))
            if fn.endswith(".log"):
                # loss values, weight norms and checksums are long runs of digits that can contain any
                # short number by chance; they are measured values, not text
                text = re.sub(r"[0-9a-f]{16}|\d+\.\d{6,}", "#", text)
            if not fn.endswith(".jsonl"):
                leaks += [(os.path.relpath(p, out), s) for s in find_leaks(text)]
    leaks += [("instruction.md", s) for s in find_leaks(open(os.path.join(out, "instruction.md")).read())]
    allowed = {k for keys in KEEP.values() for k in keys}
    for r in range(world):
        for line in open(os.path.join(data, "trace", f"rank{r}.jsonl")):
            rec = json.loads(line)
            assert set(rec) <= allowed and rec["type"] in KEEP, "internal field or step marker leaked"
    assert not leaks, f"forbidden strings in agent-visible files: {leaks[:10]}"
    instr = open(os.path.join(out, "instruction.md")).read().lower()
    for pattern in INSTRUCTION_MUST_NOT_MATCH:
        assert not re.search(pattern, instr), f"instruction matches {pattern!r}"
    assert "recorder" not in open(os.path.join(data, "src", "train.py")).read()

    # ---- cross-check: the reference solution (agent-visible files only) against tracer/replay.py
    cmp = {"entries": 0, "agree": 0, "disagreements": []}
    for g in GAPS_US:
        h, a = solver.solve(gap_us=g)
        assert sorted(a) == steps, ("the reference solution finds other complete steps", sorted(a), steps)
        for r in range(world):
            for s in steps:
                for n in names:
                    cmp["entries"] += 1
                    cmp["agree"] += h[r][s][n] == handed[g][r][s][n]
                    if h[r][s][n] != handed[g][r][s][n]:
                        cmp["disagreements"].append(["handed_over", g, r, s, n, handed[g][r][s][n], h[r][s][n]])
        for s in steps:
            for n in names:
                cmp["entries"] += 1
                cmp["agree"] += a[s][n] == applied[g][s][n]
                if a[s][n] != applied[g][s][n]:
                    cmp["disagreements"].append(["applied", g, s, n, applied[g][s][n], a[s][n]])
    cmp["disagreements"] = cmp["disagreements"][:20]

    def count(accs, all_states):
        c = {}
        for a in accs:
            k = "not graded" if len(a) == len(all_states) else a[0]
            c[k] = c.get(k, 0) + 1
        return c

    overview = {f"rank {r} step {s}": "".join("?" if len(acc_h[(r, s, n)]) == 3 else acc_h[(r, s, n)][0][0].upper()
                                               for n in names) for r in range(world) for s in steps}
    overview.update({f"applied step {s}": "".join("?" if len(acc_a[(s, n)]) == 3 else acc_a[(s, n)][0][0].upper()
                                                  for n in names) for s in steps})
    per = {}
    for q in gold["handed_over"]:
        per.setdefault(f"rank {q['rank']}", []).append(f"{q['step']}:{q['tensor']}={'/'.join(q['accepted']) if len(q['accepted']) < 3 else '?'}")
    per["applied"] = [f"{q['step']}:{q['tensor']}={'/'.join(q['accepted']) if len(q['accepted']) < 3 else '?'}" for q in gold["applied"]]
    print(json.dumps({
        "task_dir": os.path.relpath(out, ROOT), "library_py_files": n_py, "per_rank": stats, "steps": steps,
        "all_entries_handed_over": count(acc_h.values(), H_STATES),
        "all_entries_applied": count(acc_a.values(), A_STATES),
        "asked_handed_over": count([q["accepted"] for q in gold["handed_over"]], H_STATES),
        "asked_applied": count([q["accepted"] for q in gold["applied"]], A_STATES),
        "questions": per,
        "orders_the_trace_cannot_rule_out": [kw for kw, _, _ in alternatives],
        "entries_not_graded_because_they_depend_on_such_an_order": {k: len(v) for k, v in order_dependent.items()},
        "overview (I intact, C corrupted / correct, W wrong, ? not graded)": overview,
        "source": gold["source"],
        "reference_solution_vs_replay": cmp}, indent=1))
    assert cmp["agree"] == cmp["entries"], "reference solution and tracer/replay.py disagree"


if __name__ == "__main__":
    main()
