"""Build the Harbor task directory of task 2 (ZeRO stage 3, gathered parameter buffers kept and handed out again)
from a real recorded run.

usage: build.py [--run runs/z3t] [--out tasks/sharded-divergence] [--no-disguise]

Inputs (all produced by real GPU runs, see repro/z3/ and tracer/):
    RUN/bug_plain/train.log                 log of "run A" (no recorder)
    RUN/bug_traced/train.log                log of "run B" (recorder attached)
    RUN/bug_traced/trace/rankN.trace.json   internal trace of run B (tracer/join.py)
    RUN/bug_traced/loaded_modules.json      which library modules the run loaded
    third_party/z3/deepspeed                the library copy WITH THE INJECTED BUG that the runs imported
                                            (repro/z3/make_patched.py)

What the agent gets is derived mechanically, as for task 3 (taskgen/offload/build.py): the whole trace with only
the public fields; no step markers, no buffer ids, no memory ranges, no code locations, no parameter names.

Gold (tests/gold.json) comes from tracer/replay_z3.py on the internal trace (it knows which memory every operation
touched, which parameter it was for, and which tensors autograd kept for the backward pass):
    local_gradient  per rank, step, tensor: the gradient the rank computed before the averaging
    applied         per step, tensor: the averaged gradient the optimizer used
Its method was checked against the real numbers of a separate validation run (RUN/bug_validate; DECISIONS.md).
An entry is graded only if the replay gives the same definite value when two unordered operations are called
"simultaneous" within 0, 50 and 500 microseconds.

NOT done (said so in DECISIONS.md): a reference solution that derives the answers from the agent's files only.
What was checked instead: the one decision the trace has to settle - which kept buffer every gather gets
(event.query() of each candidate) - follows from the visible times for every gather of the recording, with
margins of milliseconds (build_dev/z3_pool_study.py, internal tags). solution/solve.py only writes the known
answers (an oracle for the harness), it does not derive them.
"""
import argparse
import collections
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "tracer"))
sys.path.insert(0, os.path.join(ROOT, "taskgen"))
import replay_z3  # noqa: E402
from build_task import (EXTRA_RENAMES, FORBIDDEN, KEEP, SHIPPED_MODULES, TIME_KEYS,  # noqa: E402
                        strip_comments_and_docstrings, strip_recorder_blocks)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


choose = _load(os.path.join(ROOT, "taskgen", "offload", "build.py"), "offload_build").choose

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
STATIC1 = os.path.join(ROOT, "taskgen", "static")  # task 1: Dockerfile, test.sh, solve.sh
GAPS_US = (0.0, 50.0, 500.0)
STATES = ("correct", "wrong", "unknown")
TABLES = ("local_gradient", "applied")
QUESTIONS = {"local_gradient": 6, "applied": 4}
QUESTION_SEED = 5
SOURCE_FILE = "deepspeed/runtime/zero/partition_parameters.py"
# The injected fault: free_param() keeps a gathered buffer with an event that covers only the GPU work issued on it
# so far; _take_empty_buffer() hands it to the next gather of the same size once that event has completed (used by
# all_gather_coalesced() and its handle's wait()). Tensors that autograd kept for the backward pass still point
# into the buffer.
FUNCTIONS = ("free_param", "_take_empty_buffer", "all_gather_coalesced", "_put_back")
PATCHED_PKG = os.path.join(ROOT, "third_party", "z3", "deepspeed")
EXTRA_MODULES = """deepspeed.runtime.zero.linear deepspeed.runtime.zero.parameter_offload
deepspeed.runtime.zero.partition_parameters deepspeed.runtime.zero.partitioned_param_coordinator
deepspeed.runtime.zero.partitioned_param_profiler deepspeed.runtime.zero.stage3
deepspeed.runtime.swap_tensor.partitioned_param_swapper
deepspeed.runtime.swap_tensor.partitioned_optimizer_swapper""".split()
INSTRUCTION_MUST_NOT_MATCH = (r"\brac(e|es|y|ing)\b", r"synchroni", r"\bstream", r"overwr", r"\bstale\b", r"buffer",
                              r"\breus", r"\bpool", r"\bevent", r"\bsaved?\b", r"version", r"autograd", r"gather",
                              r"\bfree(d|s|ing)?\b", r"releas", r"cach", r"persist", r"in.place", r"view")


def idea_variants():
    """Simpler (wrong) ideas of what happened: (switches of replay_z3.replay_rank, of replay_z3.grad_labels)."""
    return {
        "self_harmful": ({"self_harmless": False}, {}),  # a later gather of the same weight into its memory hurts
        "own_affected": ({}, {"own": True}),  # the weight's own gradient (and its bias's) suffers as well
        "later_affected": ({}, {"later": True}),  # parameters used after the layer suffer as well
        # every linear layer keeps, for the backward pass, a view of the memory its weight had in the forward pass
        # (true for plain PyTorch; here the library has replaced the linear function by one that keeps the weight
        # it is given; only where that is a view - the attention's input projection, split by PyTorch because the
        # queries are not the same tensor as the keys - is old memory read)
        "linear_keeps_view": ({"stale_view": ("fc1.weight", "fc2.weight", "out_proj.weight", "tok.weight")}, {}),
        # the attention layer hands its parameter to the replaced linear function as a whole (true only for
        # self-attention, where query, key and value are one tensor), so nothing reads old memory
        "attention_immune": ({"fresh_view": ("attn.in_proj_weight",)}, {}),
        # a wrong query third of an attention input projection reaches the layer's sink as well (it does not: the
        # sink is only part of the keys and values)
        "chunk_blind": ({}, {"chunk_blind": True}),
        # a kept buffer only goes to a parameter of the same size (as in an exact-size pool)
        "same_size_only": ({"same_size_only": True}, {}),
        # wrong query or key thirds of the first block's attention (every position sees only itself) still change
        # the gradients (they do not: softmax over one key is 1.0 whatever the scores)
        "window_blind": ({}, {"window_blind": True}),
        # the blocks that start as the identity (attention output projection and fc2 at zero) are like the others
        # at step 0 (they are not: no gradient enters their attention or MLP)
        "zero_start_blind": ({}, {"zero_start_blind": True}),
        # a gather of another parameter into the memory read always brings other numbers (at step 0 a block that
        # starts as a copy of another brings exactly the same ones)
        "copy_blind": ({"copy_equal": False}, {}),
    }


# Per table, the ideas each graded entry must defeat. Recording z3e (nn.MultiheadAttention with a key/value sink):
# only the attention's input projection reads old memory (PyTorch splits its weight into views because the queries
# are not the keys), and only that of block 0 from step 1 on; attention_immune is then the same as nothing_wrong.
# Version 7, recording z3q2: pool_cleared (the optimizer's empty_buffers.clear() after each step taken to empty the
# pool; it clears the list its module imported before the pool was rebound) misses 12 wrong local gradients at step
# 1; copy_blind and window_blind change no decided entry on this recording. Every decided applied entry is correct.
PLAN = {
    "local_gradient": [{"pool_cleared"}, {"pool_cleared"}, {"pool_cleared"}, {"zero_start_blind"},
                       {"same_size_only", "first_step_like_later"}, {"linear_keeps_view", "self_harmful"}],
    "applied": [{"zero_start_blind"}, {"own_affected"}, {"later_affected"}, {"linear_keeps_view", "self_harmful"}],
}


def extra_renames(text):
    for pattern, new in EXTRA_RENAMES:
        text = re.sub(pattern, new, text)
    return text


def neutral_train_script_z3(text):
    """As build_task.neutral_train_script, for repro/z3/train.py: neutral header, option names that do not echo
    the library's original option names. Nothing that is executed changes."""
    head, rest = text.split('"""', 2)[1:]
    assert head.startswith("Train a small Transformer") and "No sleeps" in head
    text = '"""Train a small Transformer language model on several GPUs (one process per GPU, torchrun)."""' + rest
    for a, b, n in (('"--prefetch"', '"--ahead"', 1), ("args.prefetch", "args.ahead", 2),
                    ('"--reuse"', '"--keep"', 1), ("args.reuse", "args.keep", 2),
                    ('"--bucket"', '"--chunk"', 1), ("args.bucket", "args.chunk", 2),
                    ('"--persist"', '"--keep-small"', 1), ("args.persist", "args.keep_small", 2)):
        assert text.count(a) == n, (a, text.count(a))
        text = text.replace(a, b)
    return re.sub(r"\n{4,}", "\n\n\n", text)


def tables(per_rank, world, n_steps, names, grad_switches=None):
    local = {}
    for r in range(world):
        rep = per_rank[r][0]
        for s in range(n_steps):
            lab = replay_z3.grad_labels({p: e["label"] for p, e in rep.get(s, {}).items()}, names, step=s,
                                        **(grad_switches or {}))
            for n in names:
                local[(r, s, n)] = lab[n]
    applied = {}
    for s in range(n_steps):
        for n in names:
            vs = [local[(r, s, n)] for r in range(world)]
            applied[(s, n)] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    return {"local_gradient": local, "applied": applied}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "z3t"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tasks", "sharded-divergence"))
    ap.add_argument("--no-disguise", action="store_true", help="development only: keep the library's real names")
    ap.add_argument("--lib", default=PATCHED_PKG)
    args = ap.parse_args()
    out = args.out
    if os.path.exists(out):
        shutil.rmtree(out)
    data = os.path.join(out, "environment", "data")
    for d in ("logs", "trace", "src"):
        os.makedirs(os.path.join(data, d))
    os.makedirs(os.path.join(out, "solution"))
    os.makedirs(os.path.join(out, "tests"))
    shipped = list(SHIPPED_MODULES) + EXTRA_MODULES

    # ---- library source (renamed), as in task 1
    pkg = os.path.abspath(args.lib)
    patched = open(os.path.join(pkg, "runtime", "zero", "partition_parameters.py")).read()
    assert "_take_empty_buffer" in patched, "not the task-2 copy of the library"
    rec0 = open(os.path.join(args.run, "bug_traced", "trace", "rank0.recorder.json")).read()
    assert os.path.relpath(pkg, ROOT) + "/" in rec0 and "site-packages/deepspeed" not in rec0, \
        "the recording was not made with the library copy that is shipped"
    # every GPU kernel must be placed on the op that launched it (a node whose profiler lost the link gives a trace
    # whose ops lack their kernels)
    jrep = open(os.path.join(args.run, "bug_traced", "join_report.txt")).read()
    for part in re.split(r"== rank\d+\n", jrep)[1:]:
        orphan = json.loads(part[:part.rindex("}") + 1])["gpu_activities_not_attributed"]
        n = sum(v for k, v in orphan.items() if not k.startswith(("Memset", "Memcpy HtoD")))
        assert n == 0, f"{n} GPU kernels without their op in {args.run}: record again"
    modules = os.path.join(args.run, "bug_traced", "loaded_modules.json")
    if args.no_disguise:
        rename, rename_path, find_leaks = (lambda t: t), (lambda p: p), (lambda t: [])
        shutil.copytree(pkg, os.path.join(data, "src", "deepspeed"),
                        ignore=lambda d, names: [n for n in names if not (n.endswith(".py") or os.path.isdir(
                            os.path.join(d, n))) or n in ("__pycache__", "git_version_info_installed.py")])
    else:
        import disguise
        tmp = os.path.join(out, ".disguise_tmp")
        os.makedirs(tmp)
        loaded = set(json.load(open(modules)))
        assert set(shipped) <= loaded, sorted(set(shipped) - loaded)
        json.dump(shipped, open(os.path.join(tmp, "modules.json"), "w"))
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
        for dirpath, _, filenames in os.walk(os.path.join(data, "src")):
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                text = open(path).read()
                for pattern, new in EXTRA_RENAMES:
                    text = re.sub(pattern, new, text)
                text = strip_comments_and_docstrings(text)
                open(path, "w").write(text)
        open(os.path.join(out, "NOTICE_upstream.txt"), "w").write(disguise.upstream_notice())
    n_py = sum(fn.endswith(".py") for _, _, fns in os.walk(os.path.join(data, "src")) for fn in fns)
    train = strip_recorder_blocks(open(os.path.join(ROOT, "repro", "z3", "train.py")).read())
    open(os.path.join(data, "src", "train.py"), "w").write(
        train if args.no_disguise else neutral_train_script_z3(extra_renames(rename(train))))
    shutil.copy2(os.path.join(ROOT, "repro", "z3", "model.py"), os.path.join(data, "src", "model.py"))

    # ---- logs
    cfg = []
    for src, dst in (("bug_plain", "run_a.log"), ("bug_traced", "run_b.log")):
        text = open(os.path.join(args.run, src, "train.log")).read()
        cfg.append(text.splitlines()[0])
        new = rename(text)
        assert re.sub(r"[A-Za-z_]+", "", new) == re.sub(r"[A-Za-z_]+", "", text), "renaming changed a number"
        open(os.path.join(data, "logs", dst), "w").write(new)
    assert cfg[0] == cfg[1], "the two runs must have the same configuration line"
    world = int(re.search(r"world_size=(\d+)", cfg[0]).group(1))
    n_steps = len(re.findall(r"^step \d+ ", open(os.path.join(args.run, "bug_traced", "train.log")).read(), re.M))

    # ---- traces: whole, internal fields and step markers removed
    stats = {}
    for rank in range(world):
        t = json.load(open(os.path.join(args.run, "bug_traced", "trace", f"rank{rank}.trace.json")))
        records = t["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        kept = [r for r in records if r["type"] in KEEP]
        t0 = min(r[k] for r in kept for k in TIME_KEYS if k in r)
        event_ids = {}
        with open(os.path.join(data, "trace", f"rank{rank}.jsonl"), "w") as f:
            for seq, r in enumerate(kept):
                o = {k: r[k] for k in KEEP[r["type"]]}
                o["seq"] = seq
                if "event" in o:
                    o["event"] = event_ids.setdefault(o["event"], len(event_ids))
                for k in TIME_KEYS:
                    if k in o:
                        o[k] = round(o[k] - t0, 1)
                f.write(json.dumps(o) + "\n")
        stats[rank] = {"records": len(kept), "dropped_internal_records": len(records) - len(kept)}

    # ---- static files
    for rel, base in (("environment/Dockerfile", STATIC1), ("tests/test.sh", STATIC1), ("solution/solve.sh", STATIC1),
                      ("task.toml", STATIC), ("tests/grade.py", STATIC)):
        shutil.copy2(os.path.join(base, rel), os.path.join(out, rel))
    sys.path.insert(0, os.path.join(ROOT, "repro", "z3"))
    from model import TinyLM
    names = [n for n, _ in TinyLM().named_parameters()]
    assert sorted(names) == sorted(replay_z3.model_names()), "replay_z3.model_names() does not match the model"
    cards = [json.load(open(os.path.join(args.run, "bug_traced", "trace", f"rank{r}.recorder.json")))["meta"]["gpu_name"]
             for r in range(world)]
    hardware = []
    for r, c in enumerate(cards):
        if hardware and hardware[-1][1] == c:
            hardware[-1][0].append(r)
        else:
            hardware.append([[r], c])
    hardware = "; ".join(("rank %d" % rs[0] if len(rs) == 1 else "ranks %d-%d" % (rs[0], rs[-1])) + ": " +
                         c.replace("NVIDIA ", "") for rs, c in hardware)

    # ---- gold from the replay, for every gap and every idea
    reps = {g: replay_z3.load_dir(os.path.join(args.run, "bug_traced", "trace"), g) for g in GAPS_US}
    replay = {g: tables(reps[g], world, n_steps, names) for g in GAPS_US}
    ideas = {}
    for i, (rep_sw, grad_sw) in idea_variants().items():
        per_rank = reps[GAPS_US[1]]
        if rep_sw:
            per_rank = {r: replay_z3.replay_rank(json.load(open(os.path.join(
                args.run, "bug_traced", "trace", f"rank{r}.trace.json")))["records"], GAPS_US[1], **rep_sw)
                for r in range(world)}
        ideas[i] = tables(per_rank, world, n_steps, names, grad_sw)
    ideas["nothing_wrong"] = {t: {k: "correct" for k in replay[GAPS_US[1]][t]} for t in TABLES}
    # the pool is emptied after every step (it is not: the optimizer clears the list its module imported before the
    # pool was rebound). Reads as build_dev/z3_pool_sim.py predicts them under that belief.
    cl_file = os.path.join(args.run, "bug_traced", "pool_cleared_reads.json")
    assert os.path.exists(cl_file), "run build_dev/z3_pool_sim.py RUN first"
    cl = json.load(open(cl_file))
    per_rank = {}
    for r in range(world):
        rep = {s: {p: dict(e) for p, e in d.items()} for s, d in reps[GAPS_US[1]][r][0].items()}
        for s in range(n_steps):
            d = rep.setdefault(s, {})
            for p in [p for p in d if "#" in p]:
                d[p]["label"] = "correct"
            for p, v in cl[str(r)].get(str(s), {}).items():
                d.setdefault(p, {})["label"] = v
        per_rank[r] = (rep, None)
    ideas["pool_cleared"] = tables(per_rank, world, n_steps, names)
    # version 8: a released buffer is back on the pool at once (it is not while the coalesced gather handle that
    # handed it out is alive: the handle keeps its _GatherBuffer objects, and the coordinator holds the handle until
    # the last parameter of that gather has been fetched).
    pf_file = os.path.join(args.run, "bug_traced", "pool_put_at_free_reads.json")
    if os.path.exists(pf_file):
        pf = json.load(open(pf_file))
        per_rank = {}
        for r in range(world):
            rep = {s: {p: dict(e) for p, e in d.items()} for s, d in reps[GAPS_US[1]][r][0].items()}
            for s in range(n_steps):
                d = rep.setdefault(s, {})
                for p in [p for p in d if "#" in p]:
                    d[p]["label"] = "correct"
                for p, v in pf[str(r)].get(str(s), {}).items():
                    d.setdefault(p, {})["label"] = v
            per_rank[r] = (rep, None)
        ideas["put_at_free"] = tables(per_rank, world, n_steps, names)
    # the first step goes like the later ones (as if the pool already held kept buffers in its forward pass)
    base = replay[GAPS_US[1]]
    ideas["first_step_like_later"] = {
        "local_gradient": {k: base["local_gradient"][(k[0], 1, k[2])] if k[1] == 0 else v
                           for k, v in base["local_gradient"].items()},
        "applied": {k: base["applied"][(1, k[1])] if k[0] == 0 else v for k, v in base["applied"].items()}}
    acc = {}
    for t in TABLES:
        acc[t] = {}
        for key in replay[GAPS_US[0]][t]:
            vals = [replay[g][t][key] for g in GAPS_US]
            acc[t][key] = [vals[0]] if len(set(vals)) == 1 and vals[0] != "unknown" else list(STATES)
    # entries that hang on a pool lookup whose answer the trace does not show clearly (build_dev/z3_pool_sim.py ->
    # RUN/bug_traced/pool_undecided.json): undecided, like the races of the replay
    und_file = os.path.join(args.run, "bug_traced", "pool_undecided.json")
    assert os.path.exists(und_file), "run build_dev/z3_pool_sim.py RUN first"
    und = json.load(open(und_file))
    for t in TABLES:
        for key in und[t]:
            acc[t][tuple(key)] = list(STATES)
    print("undecided by unclear pool lookups:", {t: len(und[t]) for t in TABLES})
    for t in TABLES:
        dec = {k: v[0] for k, v in acc[t].items() if len(v) == 1}
        print(f"{t}: decided {len(dec)} {dict(collections.Counter(dec.values()))} undecided {len(acc[t]) - len(dec)}")
        for i in sorted(ideas):
            bad = [k for k, v in dec.items() if ideas[i][t].get(k) != v]
            print(f"    idea {i:16s} wrong on {len(bad)}: gold " + str(dict(collections.Counter(dec[k] for k in bad))))

    # ---- questions
    rng = random.Random(QUESTION_SEED)
    q, notes = {}, {}
    for t in TABLES:
        keys = sorted(acc[t])
        n_undecided = sum(len(v) > 1 for v in acc[t].values())
        q[t], notes[t] = choose(acc[t], {i: ideas[i][t] for i in ideas}, keys, PLAN[t], min(1, n_undecided), rng)
    n_listed = sum(len(q[t]) for t in TABLES)
    questions = {
        "local_gradient": [{"rank": r, "step": s, "tensor": n} for r, s, n in q["local_gradient"]],
        "applied": [{"step": s, "tensor": n} for s, n in q["applied"]],
    }
    with open(os.path.join(data, "questions.json"), "w") as f:
        f.write("{\n" + ",\n".join(' "%s": [\n%s\n ]' % (k, ",\n".join("  " + json.dumps(x) for x in v))
                                    for k, v in questions.items()) + "\n}\n")
    assert json.load(open(os.path.join(data, "questions.json"))) == questions
    gold = {
        "source": {"source_file_suffix": rename_path(SOURCE_FILE), "functions": [rename(f) for f in FUNCTIONS],
                   "functions_not_accepted_examples": [rename("fetch_sub_module"), rename("release_sub_module")]},
        "produced_by": "taskgen/z3/build.py from tracer/replay_z3.py",
        "gaps_us": list(GAPS_US),
    }
    for t in TABLES:
        gold[t] = [dict(e, accepted=acc[t][k], graded=len(acc[t][k]) == 1) for e, k in zip(questions[t], q[t])]
    n_graded = sum(e["graded"] for t in TABLES for e in gold[t])
    assert n_graded == sum(QUESTIONS.values()), n_graded
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)
    json.dump({t: [list(k) + [v] for k, v in acc[t].items()] for t in acc},
              open(os.path.join(out, "tests", "gold_all_entries.json"), "w"))
    # oracle for the harness: writes the known answers (does NOT derive them)
    known = {"source_file": rename_path(SOURCE_FILE), "function": rename(FUNCTIONS[0]),
             "explanation": "oracle: known answers"}
    for t in TABLES:
        known[t] = [dict(e, value=acc[t][k][0]) for e, k in zip(questions[t], q[t])]
    with open(os.path.join(out, "solution", "solve.py"), "w") as f:
        f.write('"""Oracle for the harness: writes the known answers. It does NOT derive them from /app."""\n'
                "import json, os\n"
                f"ANSWER = {json.dumps(known, indent=1)}\n"
                'json.dump(ANSWER, open(os.path.join(os.environ.get("APP_DIR", "/app"), "answer.json"), "w"), indent=1)\n')

    fill = {"@NTENSORS@": len(names), "@NQUESTIONS@": n_listed, "@HARDWARE@": hardware}
    for src, dst in ((os.path.join(STATIC, "instruction.md"), os.path.join(out, "instruction.md")),
                     (os.path.join(STATIC, "trace_docs", "README.md"), os.path.join(data, "trace", "README.md"))):
        text = open(src).read()
        for a, b in fill.items():
            text = text.replace(a, str(b))
        text = rename(text)
        assert not re.search(r"@[A-Z]+@", text), f"placeholder left in {dst}"
        open(dst, "w").write(text)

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

    def count(t):
        return dict(collections.Counter(v[0] if len(v) == 1 else "not graded" for v in acc[t].values()))

    print(json.dumps({
        "task_dir": os.path.relpath(out, ROOT), "library_py_files": n_py, "per_rank": stats,
        "entries": {t: count(t) for t in acc},
        "questions": {t: [[list(k), acc[t][k][0] if len(acc[t][k]) == 1 else "?", notes[t][k]] for k in q[t]]
                      for t in q},
        "source": gold["source"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
