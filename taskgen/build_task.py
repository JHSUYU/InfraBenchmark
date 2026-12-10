"""Build the Harbor task directory from a real recorded run.

usage: build_task.py [--run runs/v3] [--out tasks/deepspeed-silent-divergence]

Inputs (all produced by real GPU runs, see repro/ and tracer/):
    RUN/buggy_plain/train.log                log of "run A" (no recorder)
    RUN/buggy_traced/train.log               log of "run B" (recorder attached)
    RUN/buggy_traced/trace/rankN.trace.json  internal trace of run B (tracer/join.py)
    the deepspeed package installed in .venv (0.14.2)

What the agent gets is derived mechanically:
    trace/rankN.jsonl   internal trace from the step_begin of step FIRST_STEP on,
                        with ONLY these fields kept:
                        seq, type, name, stream, event, step (markers only),
                        t_us, t_submit_us, t_start_us, t_end_us, kernels
                        -> no buffer ids, no memory ranges, no code locations,
                           no parameter names. seq and times are renumbered to
                           start at 0.
    src/deepspeed/      the .py files of the installed package, minus the file
                        that states the version
    src/train.py        repro/train.py with the recorder blocks cut out

The question (which rank, which step) is chosen by a fixed rule, and the gold
file (tests/gold.json) is computed by tracer/replay.py from the internal
trace. Neither is written by hand.

Gold, per parameter tensor: what the rank handed over to the averaging was
"intact", "corrupted" or "unknown" (see tracer/replay.py). The replay calls two
unordered operations "simultaneous" if they ran closer than a gap; a tensor is
graded only if it gets the same definite state with a gap of 0, 50 and 500
microseconds. So the graded answers do not depend on where exactly one draws
the line.

Last step of the build: the reference solution, which reads only what the agent
gets, is run for every rank and step (and each of the three gaps) and compared
with tracer/replay.py.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from replay import classify as classify_replay, replay_rank  # noqa: E402

STATIC = os.path.join(ROOT, "taskgen", "static")
FIRST_STEP = 1  # the trace given to the agent starts here (step 0 is cut off)
GAPS_US = (0.0, 50.0, 500.0)  # a tensor is graded only if its state is the same for all of these
STATES = ("intact", "corrupted", "unknown")
KEEP = {
    "op": ("seq", "type", "name", "stream", "t_submit_us", "t_start_us", "t_end_us", "kernels"),
    "event_record": ("seq", "type", "event", "stream", "t_us"),
    "event_wait": ("seq", "type", "event", "stream", "t_us"),
    "sync_stream": ("seq", "type", "stream", "t_us"),
    "sync_device": ("seq", "type", "t_us"),
    "sync_event": ("seq", "type", "event", "t_us"),
    "step_begin": ("seq", "type", "step", "t_us"),
}
TIME_KEYS = ("t_us", "t_submit_us", "t_start_us", "t_end_us")
# Strings that must not appear anywhere in what the agent sees.
FORBIDDEN = [
    os.environ.get("USER", "\0"), "/u/", "/home/", "site-packages", "affogato", "lynx", "cheetah", "jaguar",
    "0.14.2", "0.14.3", "5545", "5606"
]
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


def accepted_answers(states_per_gap, oversized):
    """Accepted answers for one tensor, given its state for each gap."""
    if len(set(states_per_gap)) != 1 or states_per_gap[0] == "unknown":
        return list(STATES)  # not graded
    if oversized:
        # Reduced in its own gradient memory. It was intact in this run (the recorder saw no reuse of that
        # memory), but the agent's files cannot show whether freed memory was reused: "unknown" is fair.
        assert states_per_gap[0] == "intact", "an oversized parameter is corrupted: review the grading rule"
        return ["intact", "unknown"]
    return [states_per_gap[0]]


def choose_question(accepted):
    """Fixed rule: among all (rank, step >= FIRST_STEP) take the one with (1) the largest
    min(#tensors that must be "intact", #tensors that must be "corrupted"), (2) most graded tensors;
    ties go to the lowest rank, then the lowest step."""
    best = None
    for rank, steps in accepted.items():
        for step, table in steps.items():
            if step < FIRST_STEP:
                continue
            n_int = sum(a == ["intact"] for a in table.values())
            n_cor = sum(a == ["corrupted"] for a in table.values())
            key = (min(n_int, n_cor), sum(len(a) < len(STATES) for a in table.values()), -rank, -step)
            if best is None or key > best[0]:
                best = (key, rank, step)
    assert best is not None and best[0][0] > 0, "no (rank, step) qualifies"
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v3"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tasks", "deepspeed-silent-divergence"))
    args = ap.parse_args()
    out = args.out
    if os.path.exists(out):
        shutil.rmtree(out)
    data = os.path.join(out, "environment", "data")
    for d in ("logs", "trace", "src"):
        os.makedirs(os.path.join(data, d))
    os.makedirs(os.path.join(out, "solution"))
    os.makedirs(os.path.join(out, "tests"))

    # ---- logs (rank 0 logs of the two real runs of the same command, unmodified)
    shutil.copy2(os.path.join(args.run, "buggy_plain", "train.log"), os.path.join(data, "logs", "run_a.log"))
    shutil.copy2(os.path.join(args.run, "buggy_traced", "train.log"), os.path.join(data, "logs", "run_b.log"))
    cfg = [open(os.path.join(data, "logs", f)).readline() for f in ("run_a.log", "run_b.log")]
    assert cfg[0] == cfg[1], "the two runs must have the same configuration line"
    bucket_size = int(re.search(r"reduce_bucket_size=(\d+)", cfg[0]).group(1))

    # ---- traces (cut off before FIRST_STEP, internal fields removed) + what each rank contributed
    states, stats, last_step, foreign = {g: {} for g in GAPS_US}, {}, None, {}
    rank = 0
    while True:
        path = os.path.join(args.run, "buggy_traced", "trace", f"rank{rank}.trace.json")
        if not os.path.exists(path):
            break
        t = json.load(open(path))
        records = t["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        for g in GAPS_US:
            reps = replay_rank(t, g)
            states[g][rank] = {step: classify_replay(rep) for step, rep in reps.items()}
            for rep in reps.values():
                for k, v in rep["foreign_writers"].items():
                    foreign[k] = foreign.get(k, 0) + v
        start = next(i for i, r in enumerate(records) if r["type"] == "step_begin" and r["step"] == FIRST_STEP)
        kept = records[start:]
        t0 = min(r[k] for r in kept for k in TIME_KEYS if k in r)
        recorded = {r["event"] for r in kept if r["type"] == "event_record"}
        assert all(r["event"] in recorded for r in kept if r["type"] in ("event_wait", "sync_event")), \
            "a kept record waits for an event that was recorded in the part that is cut off"
        with open(os.path.join(data, "trace", f"rank{rank}.jsonl"), "w") as f:
            for seq, r in enumerate(kept):
                o = {k: r[k] for k in KEEP[r["type"]]}
                o["seq"] = seq
                for k in TIME_KEYS:
                    if k in o:
                        o[k] = round(o[k] - t0, 1)
                f.write(json.dumps(o) + "\n")
        last_step = max(r["step"] for r in kept if r["type"] == "step_begin")
        stats[rank] = {"records_total": len(records), "records_given": len(kept)}
        rank += 1
    n_ranks = rank
    assert n_ranks > 0, "no traces found"

    # ---- the question and its gold answer
    assert not foreign, f"unrelated operations wrote memory that a reduction still used: {foreign}"
    sys.path.insert(0, os.path.join(ROOT, "repro"))
    from model import MixedMLP  # only for the names, in model.named_parameters() order
    names = [n for n, _ in MixedMLP().named_parameters()]
    accepted = {}
    for r in range(n_ranks):
        accepted[r] = {}
        for step, table in states[GAPS_US[0]][r].items():
            assert sorted(table) == sorted(names), "unexpected parameter names"
            accepted[r][step] = {n: accepted_answers([states[g][r][step][n]["state"] for g in GAPS_US],
                                                     table[n]["elements"] > bucket_size) for n in names}
    q_rank, q_step = choose_question(accepted)
    gold = {
        "rank": q_rank,
        "step": q_step,
        "accepted": accepted[q_rank][q_step],
        "produced_by": "taskgen/build_task.py from tracer/replay.py; question chosen by choose_question()",
        "gaps_us": list(GAPS_US),
    }
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)

    # ---- static files (some with the question filled in)
    for rel in ("task.toml", "environment/Dockerfile", "solution/solve.py", "tests/test.sh", "tests/grade.py"):
        shutil.copy2(os.path.join(STATIC, rel), os.path.join(out, rel))
    fill = {"@RANK@": q_rank, "@STEP@": q_step, "@FIRST@": FIRST_STEP, "@LAST@": last_step,
            "@NTENSORS@": len(names)}
    for src, dst in ((os.path.join(STATIC, "instruction.md"), os.path.join(out, "instruction.md")),
                     (os.path.join(STATIC, "trace_docs", "README.md"), os.path.join(data, "trace", "README.md")),
                     (os.path.join(STATIC, "solution", "solve.sh"), os.path.join(out, "solution", "solve.sh"))):
        text = open(src).read()
        for a, b in fill.items():
            text = text.replace(a, str(b))
        assert "@" not in text, f"placeholder left in {dst}"
        open(dst, "w").write(text)
        shutil.copymode(src, dst)

    # ---- source
    import importlib.util
    pkg = os.path.dirname(importlib.util.find_spec("deepspeed").origin)  # located without importing it
    n_py = 0
    for dirpath, dirnames, filenames in os.walk(pkg):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if not fn.endswith(".py") or fn == "git_version_info_installed.py":
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), os.path.dirname(pkg))
            dst = os.path.join(data, "src", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(dirpath, fn), dst)
            n_py += 1
    open(os.path.join(data, "src", "THIRD_PARTY_NOTICE.txt"), "w").write(
        "src/deepspeed/ contains Python source files of the DeepSpeed library\n"
        "(https://github.com/deepspeedai/DeepSpeed), distributed under the Apache License 2.0.\n"
        "The files are unmodified. Non-Python files and one generated build-info file are not included.\n")
    train = strip_recorder_blocks(open(os.path.join(ROOT, "repro", "train.py")).read())
    open(os.path.join(data, "src", "train.py"), "w").write(train)
    shutil.copy2(os.path.join(ROOT, "repro", "model.py"), os.path.join(data, "src", "model.py"))

    # ---- checks on what the agent can see
    leaks = []
    for dirpath, _, filenames in os.walk(os.path.join(out, "environment")):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            text = open(p, errors="replace").read()
            in_library = os.sep + os.path.join("src", "deepspeed") + os.sep in p
            is_numeric_data = fn.endswith(".jsonl") or fn.endswith(".log")
            for s in FORBIDDEN:
                if s in ("5545", "5606") and is_numeric_data:
                    continue  # these are issue numbers; in traces and logs any digit run can occur
                if s in text:
                    # library source legitimately contains strings such as "/home/" in comments
                    if in_library and s in ("/home/", "site-packages", "/u/", "5545", "5606"):
                        continue
                    leaks.append((os.path.relpath(p, out), s))
    allowed = {k for keys in KEEP.values() for k in keys}
    for r in range(n_ranks):
        for line in open(os.path.join(data, "trace", f"rank{r}.jsonl")):
            assert set(json.loads(line)) <= allowed, "internal field leaked"
    assert not leaks, f"forbidden strings in agent-visible files: {leaks[:10]}"
    instr = open(os.path.join(out, "instruction.md")).read().lower()
    for pattern in INSTRUCTION_MUST_NOT_MATCH:
        assert not re.search(pattern, instr), f"instruction matches {pattern!r}"
    assert "recorder" not in open(os.path.join(data, "src", "train.py")).read()

    # ---- cross-check: the reference solution (agent-visible files only) against tracer/replay.py,
    #      for every rank, every step that is in the trace given to the agent, and every gap
    cmp = {"entries": 0, "agree": 0, "disagreements": []}
    for g in GAPS_US:
        dump = os.path.join(out, "tests", ".solver_dump.json")
        subprocess.run([sys.executable, os.path.join(out, "solution", "solve.py"), "--gap-us", str(g), "--dump-all",
                        dump], check=True, env=dict(os.environ, APP_DIR=data))
        solver = json.load(open(dump))
        os.remove(dump)
        for r in range(n_ranks):
            for step, table in states[g][r].items():
                if step < FIRST_STEP:
                    continue
                for name, x in table.items():
                    got = solver[str(r)][str(step)][name]
                    cmp["entries"] += 1
                    cmp["agree"] += got == x["state"]
                    if got != x["state"]:
                        cmp["disagreements"].append([g, r, step, name, x["state"], got])
    cmp["disagreements"] = cmp["disagreements"][:20]

    counts = {}
    for a in gold["accepted"].values():
        k = "not graded" if len(a) == len(STATES) else " or ".join(a)
        counts[k] = counts.get(k, 0) + 1
    overview = {}
    for r in range(n_ranks):
        for step, table in accepted[r].items():
            if step >= FIRST_STEP:
                overview[f"rank {r} step {step}"] = "".join(
                    "?" if len(table[n]) == len(STATES) else "o" if len(table[n]) == 2 else table[n][0][0].upper()
                    for n in names)
    print(json.dumps({"task_dir": os.path.relpath(out, ROOT), "ranks": n_ranks, "library_py_files": n_py,
                      "per_rank": stats, "question": {"rank": q_rank, "step": q_step}, "gold_entries": counts,
                      "gold_overview (I intact, C corrupted, o oversized, ? not graded)": overview,
                      "reference_solution_vs_replay": cmp}, indent=1))
    assert cmp["agree"] == cmp["entries"], "reference solution and tracer/replay.py disagree"


if __name__ == "__main__":
    main()
