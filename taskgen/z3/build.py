"""Build the Harbor task directory of task 2 (ZeRO stage 3; a gradient copied into the reduction bucket while its
memory is already back in the compute stream's pool) from a real recorded run.

usage: build.py [--run runs/z3v16] [--out tasks/sharded-divergence] [--no-disguise]

Inputs (all produced by real GPU runs, see repro/z3/ and tracer/):
    RUN/bug_plain/train.log                    log of "run A" (no recorder)
    RUN/bug_traced/train.log                   log of "run B" (recorder attached)
    RUN/bug_traced/trace/rankN.trace.json      internal trace of run B (tracer/join.py)
    RUN/bug_traced/trace/rankN.allocator.pickle  PyTorch's own allocator log of run B (not shipped)
    RUN/bug_traced/loaded_modules.json         which library modules the run loaded
    third_party/z3/deepspeed                   the library copy WITH THE INJECTED BUG that the runs imported
                                               (repro/z3/make_patched.py)

What the agent gets is derived mechanically, as for task 3 (taskgen/offload/build.py): the whole trace with only
the public fields; no step markers, no memory ranges, no code locations, no parameter names.

Gold (tests/gold.json) comes from tracer/grad_copy_z3.py on the internal trace (it knows which memory every
operation touched and which parameter every bucket copy was for):
    local_gradient  per rank, step, tensor: what the rank put into the averaging for that tensor
    applied         per step, tensor: the averaged gradient the optimizer used
Only the four kinds of large weight tensors are asked (fc1, fc2, the attention's input projection, the shared
embedding / output weight). Version 12: the bucket buffers (torch.empty, no GPU work, not in the trace) share the
compute stream's pool with the gradients, and a gradient's block is free only when the hook returns. The pool is
replayed with real addresses by tracer/pool_z3.py (0 differences against the allocator's log), which also gives
the answers of the wrong beliefs "at_swap" and "no_bufs". The method was checked against the real numbers of a
separate validation run (RUN/bug_validate; DECISIONS.md). An entry is graded only if its label is the same
  - when two unordered operations are called "simultaneous" within 0, 50 and 500 microseconds,
  - on the other starting layouts of the pool (pool_z3.VARIANTS: the recording does not show the pool before it),
  - when a delayed free (pending stream use) that ended within CLOSE_US of the allocation next to it is taken on
    the other side of that allocation.

Reference solution (solution/solver, from taskgen/z3/solver): derives the answers from the agent's files only
(standard library), written by a pilot agent plus the buf_0 hold; graded entries are those it answers right under
every starting layout it knows (SOLVER_PRESETS).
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
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "tracer"))
sys.path.insert(0, os.path.join(ROOT, "taskgen"))
import grad_copy_z3  # noqa: E402
import pool_z3  # noqa: E402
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
GAPS_US = grad_copy_z3.GAPS_US
STATES = ("correct", "wrong", "unknown")
TABLES = ("local_gradient", "applied")
QUESTIONS = {"local_gradient": 6, "applied": 4}
QUESTION_SEED = 5
SOURCE_FILE = "deepspeed/runtime/zero/stage3.py"
# The injected fault: __add_grad_to_ipg_bucket() copies the gradient into the bucket on the reduce stream and drops
# the gradient's memory (param.grad.data = bucket slice) after a record_stream() for the gradient's own allocation
# stream, which PyTorch ignores (version 13; versions 11-12 had no record_stream() there at all).
FUNCTIONS = ("__add_grad_to_ipg_bucket",)
NOT_ACCEPTED = ("partition_grads", "__reduce_and_partition_ipg_grads")
PATCHED_PKG = os.path.join(ROOT, "third_party", "z3", "deepspeed")
SOLVER = os.path.join(HERE, "solver")
SOLVER_B = os.path.join(HERE, "solver_b")
# the starting layouts of the reference solver (its robust_presets) that the real allocator log does not contradict;
# "ohole"/"ohole2" (a free hole of the optimizer buffer's size at the start) make it wrong on 44 entries
SOLVER_PRESETS = ("base", "isolated_low", "pad", "twofree", "isolated_high", "isolated_low_exact")
EXTRA_MODULES = """deepspeed.runtime.zero.linear deepspeed.runtime.zero.parameter_offload
deepspeed.runtime.zero.partition_parameters deepspeed.runtime.zero.partitioned_param_coordinator
deepspeed.runtime.zero.partitioned_param_profiler deepspeed.runtime.zero.stage3
deepspeed.runtime.swap_tensor.partitioned_param_swapper
deepspeed.runtime.swap_tensor.partitioned_optimizer_swapper""".split()
INSTRUCTION_MUST_NOT_MATCH = (r"\brac(e|es|y|ing)\b", r"synchroni", r"\bstream", r"overwr", r"\bstale\b", r"buffer",
                              r"\breus", r"\bpool", r"\bevent", r"\bsaved?\b", r"version", r"autograd", r"gather",
                              r"\bfree(d|s|ing)?\b", r"releas", r"cach", r"persist", r"in.place", r"view", r"bucket",
                              r"alloc", r"record_stream", r"copy")
DELAY_US = 1000.0  # "delayed": the read started at least this long after the host issued it
MIB = 1 << 20


def next_large_write(recs_by_seq, ops_after, read, compute_stream, same_bytes=None):
    """The first op on the compute stream issued after `read` that writes a range of more than 1 MiB (of exactly
    same_bytes bytes, if given)."""
    for o in ops_after(read["seq"]):
        if o["stream"] != compute_stream:
            continue
        for w in o.get("writes", ()):
            if (w[2] > MIB and same_bytes is None) or w[2] == same_bytes:
                return o
    return None


def idea_labels(recs, reads, gap):
    """Simpler (wrong) ideas of what happened, per (step, parameter) of one rank; each is a dict like reads."""
    ops = sorted((r for r in recs if r["type"] == "op"), key=lambda r: r["seq"])
    seqs = [o["seq"] for o in ops]
    import bisect

    def ops_after(seq):
        return ops[bisect.bisect_right(seqs, seq):]

    compute_stream = collections.Counter(o["stream"] for o in ops).most_common(1)[0][0]
    out = collections.defaultdict(dict)
    for (s, p), e in reads.items():
        rd = e["read"]
        gold = e["labels"][gap]
        delayed = rd["t_start_us"] - rd["t_submit_us"] >= DELAY_US
        out["nothing_wrong"][(s, p)] = "correct"
        # an entry is wrong when the reduction read it late (behind communication)
        out["delayed_wrong"][(s, p)] = "wrong" if delayed else "correct"
        # every large gradient goes through the bucket copy (the size check against reduce_bucket_size missed): a
        # gradient that was not copied is taken as freed at once, overwritten by the next large block - which comes
        # right after it in every block (the next fc2) but not after the last one (the shared weight)
        if e["copied"]:
            out["all_copied"][(s, p)] = gold
        else:
            nxt = next_large_write(None, ops_after, rd, compute_stream)
            out["all_copied"][(s, p)] = "wrong" if delayed and nxt is not None and \
                nxt["t_end_us"] + gap <= rd["t_start_us"] else "correct"
        # a freed gradient is overwritten by the very next large block the compute stream gets (it is not when the
        # attention projection's block of the layer before is still held for the reduce stream: the projection then
        # goes there, and the gradient survives until the next fc2)
        # / ... only by the next block of the same size
        for name, same in (("next_alloc_overwrites", False), ("same_size_only", True)):
            if not e["copied"]:
                out[name][(s, p)] = "correct"
                continue
            nbytes = max(x[2] for x in rd["reads"])
            nxt = next_large_write(None, ops_after, rd, compute_stream, nbytes if same else None)
            out[name][(s, p)] = "wrong" if nxt is not None and nxt["t_end_us"] + gap <= rd["t_start_us"] else "correct"
    return out


# A block freed with a pending stream use is free once the GPU has finished the work before the free; the reader
# compares that with the time of the next allocation. Answers that hang on such a pair less than this apart are
# not graded.
CLOSE_US = 1000.0

# Per table, the ideas each graded entry must defeat. Version 16 on recording z3v16: no_hold (the first bucket
# buffer of a backward pass taken as free once its bucket is reduced; backward()'s local buf_0 holds it to the end
# of the pass), no_clone (the bucket copy reads the matmul output, held until the hook returns: the model of the
# pilots that passed versions 12-14), no_clone_at_swap, nothing_wrong (record_stream taken as working).
# Version 16b: solver_no_hold is the reference solver without the hold (what both pilots of version 16 did), wrong
# under every starting layout; 6 of the 10 graded entries need the hold.
PLAN = {
    "local_gradient": [{"solver_no_hold", "no_hold"}, {"solver_no_hold", "no_clone"},
                       {"solver_no_hold", "delayed_wrong"}, {"solver_no_hold", "nothing_wrong"},
                       {"no_clone", "nothing_wrong"}, {"delayed_wrong", "all_copied"}],
    "applied": [{"solver_no_hold", "no_hold"}, {"solver_no_hold", "no_clone"},
                {"no_clone", "delayed_wrong"}, {"no_clone_at_swap", "nothing_wrong"}],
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


def tables(per_rank_labels, world, n_steps, large):
    """per_rank_labels[r][(step, param)] -> label. Returns {"local_gradient": {(r, s, p): v}, "applied": {(s, p): v}}."""
    local = {(r, s, p): per_rank_labels[r][(s, p)] for r in range(world) for s in range(n_steps) for p in large}
    applied = {}
    for s in range(n_steps):
        for p in large:
            vs = [local[(r, s, p)] for r in range(world)]
            applied[(s, p)] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    return {"local_gradient": local, "applied": applied}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "z3v16"))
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
    patched = open(os.path.join(pkg, "runtime", "zero", "stage3.py")).read()
    body = patched.split("def __add_grad_to_ipg_bucket")[1].split("\n    def ")[0]
    assert ("copy_(param.grad" in body and "record_stream(grad_stream)" in body
            and body.index("grad_stream = ") < body.index("with get_accelerator().stream")), \
        "not the task-2 copy of the library"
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
    model = TinyLM()
    names = [n for n, _ in model.named_parameters()]
    sizes = {n: p.numel() for n, p in model.named_parameters()}
    large = grad_copy_z3.large_names(names)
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

    # ---- gold from the internal trace, for every gap; and the simpler ideas
    reads, idea_per_rank, belief = {}, collections.defaultdict(dict), {}
    tdir = os.path.join(args.run, "bug_traced", "trace")
    for r in range(world):
        recs = json.load(open(os.path.join(tdir, f"rank{r}.trace.json")))["records"]
        reads[r] = grad_copy_z3.gradient_reads(recs, names, sizes)
        assert set(reads[r]) == {(s, p) for s in range(n_steps) for p in large}, "a large gradient without its read"
        for i, lab in idea_labels(recs, reads[r], GAPS_US[1]).items():
            idea_per_rank[i][r] = lab
        # the compute stream's pool replayed with real addresses (tracer/pool_z3.py): the wrong beliefs, and the
        # real order on other starting layouts
        moves, move_info = pool_z3.close_moves(recs, CLOSE_US)
        belief[r], n_diff, n_alloc = pool_z3.belief_labels(tdir, r, recs, GAPS_US, extra_orders=moves)
        # a delayed free that ended within CLOSE_US of the allocation next to it, taken on the other side of it: an
        # answer that then changes is not graded (the variant "close" below)
        fragile = {k for name in move_info for k in belief[r]["real"]
                   if any(belief[r][name][k][g] != belief[r]["real"][k][g] for g in GAPS_US)}
        belief[r]["close"] = {k: ({g: "unknown" for g in GAPS_US} if k in fragile else v)
                              for k, v in belief[r]["real"].items()}
        print(f"rank {r}: {len(move_info)} delayed frees within {CLOSE_US / 1000:g} ms of an allocation; "
              f"answers that depend on one: {len(fragile)}")
        assert n_diff == 0, f"rank {r}: the pool replay puts {n_diff} of {n_alloc} blocks elsewhere than the real one"
        same = sum(belief[r]["real"][k][GAPS_US[0]] == reads[r][k]["labels"][GAPS_US[0]] for k in belief[r]["real"])
        assert same == len(belief[r]["real"]), f"rank {r}: replay and gold differ on {len(belief[r]['real']) - same}"
        for kind in pool_z3.KINDS[1:]:
            idea_per_rank[kind][r] = {k: belief[r][kind][k][GAPS_US[1]] if k in belief[r][kind] else "correct"
                                      for k in reads[r]}
    # an entry is graded only if its label is the same for every gap AND every starting layout of the pool
    variants = [None, "close"] + ["real_" + v for v in pool_z3.VARIANTS[1:]]

    def per_rank(g, v):
        return {r: {k: (belief[r][v][k][g] if v and k in belief[r][v] else e["labels"][g])
                    for k, e in reads[r].items()} for r in range(world)}
    replay = {(g, v): tables(per_rank(g, v), world, n_steps, large) for g in GAPS_US for v in variants}
    ideas = {i: tables(per_rank, world, n_steps, large) for i, per_rank in idea_per_rank.items()}
    # the first step goes like the later ones
    base = replay[(GAPS_US[1], None)]
    ideas["first_step_like_later"] = {
        "local_gradient": {k: base["local_gradient"][(k[0], 1, k[2])] if k[1] == 0 else v
                           for k, v in base["local_gradient"].items()},
        "applied": {k: base["applied"][(1, k[1])] if k[0] == 0 else v for k, v in base["applied"].items()}}
    # the reference solver (taskgen/z3/solver: only the agent's files and the standard library) under every starting
    # layout it knows, and the same solver without the hold of backward()'s local buf_0 (the model of the pilots of
    # version 16) as an idea
    def run_solver(preset, hold):
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "all.json")
            subprocess.run([sys.executable, "-I", "-B", os.path.join(SOLVER, "solve.py"), "--preset", preset, "--all", dst],
                           env=dict(os.environ, APP_DIR=data, HOLD_BUF0=hold), check=True)
            ent = json.load(open(dst))
        lab = {r: {} for r in range(world)}
        for k, v in ent.items():
            r, st, n = k.split("|")
            lab[int(r)][(int(st), n)] = "unknown" if v == "ambiguous" else v
        return {r: {k: lab[r].get(k, "correct") for k in reads[r]} for r in range(world)}
    solver = {pr: tables(run_solver(pr, "1"), world, n_steps, large) for pr in SOLVER_PRESETS}
    # second reference solver (taskgen/z3/solver_b, another pilot's replay with its own starting layout)
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, "all.json")
        subprocess.run([sys.executable, "-I", "-B", os.path.join(SOLVER_B, "solve_b.py"), "--all", dst],
                       env=dict(os.environ, APP_DIR=data), check=True)
        ent_b = json.load(open(dst))
    lab_b = {r: {} for r in range(world)}
    for k, v in ent_b.items():
        r, st, n = k.split("|")
        lab_b[int(r)][(int(st), n)] = v
    solver["solver_b"] = tables({r: {k: lab_b[r].get(k, "correct") for k in reads[r]} for r in range(world)},
                                world, n_steps, large)
    no_hold_runs = {pr: tables(run_solver(pr, "0"), world, n_steps, large) for pr in SOLVER_PRESETS}
    acc = {}
    for t in TABLES:
        acc[t] = {}
        for key in replay[(GAPS_US[0], None)][t]:
            vals = [replay[gv][t][key] for gv in replay]
            acc[t][key] = [vals[0]] if len(set(vals)) == 1 and vals[0] != "unknown" else list(STATES)
            # graded only if both reference solvers give the gold answer (the first under every starting layout)
            if len(acc[t][key]) == 1 and any(x[t][key] != vals[0] for x in solver.values()):
                acc[t][key] = list(STATES)
    # the pilots' model: wrong on an entry only if it is wrong under every starting layout
    ideas["solver_no_hold"] = {t: {k: next((x[t][k] for x in no_hold_runs.values() if len(acc[t][k]) == 1
                                            and x[t][k] == acc[t][k][0]), no_hold_runs["base"][t][k])
                                   for k in acc[t]} for t in TABLES}
    for t in TABLES:
        print(t, "graded entries the solver gets right only with the hold of buf_0:",
              sum(1 for k, v in acc[t].items() if len(v) == 1 and ideas["solver_no_hold"][t][k] != v[0]))
    copied = collections.Counter((p.split(".")[-2] if p.startswith("blocks.") else p, e["copied"])
                                 for r in range(world) for (s, p), e in reads[r].items())
    print("large gradients copied into the bucket (kind, copied): count", dict(copied))
    for t in TABLES:
        dec = {k: v[0] for k, v in acc[t].items() if len(v) == 1}
        print(f"{t}: decided {len(dec)} {dict(collections.Counter(dec.values()))} undecided {len(acc[t]) - len(dec)}")
        for i in sorted(ideas):
            bad = [k for k, v in dec.items() if ideas[i][t].get(k) != v]
            print(f"    idea {i:22s} wrong on {len(bad)}: gold " + str(dict(collections.Counter(dec[k] for k in bad))))
        if os.environ.get("Z3_PAIRS"):  # development: entries that two ideas both get wrong, by gold label
            names = sorted(ideas)
            for x in range(len(names)):
                for y in range(x + 1, len(names)):
                    both = [k for k, v in dec.items() if ideas[names[x]][t].get(k) != v and ideas[names[y]][t].get(k) != v]
                    if both and any(n in names[x] + names[y] for n in ("no_clone", "no_hold")):
                        print(f"    pair {names[x]} + {names[y]}: {dict(collections.Counter(dec[k] for k in both))}")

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
    # the method's name-mangled form, with the class name as the agent's copy of the source has it
    shipped_src = open(os.path.join(data, "src", rename_path(SOURCE_FILE))).read()
    mangled = []
    for f in FUNCTIONS:
        head = shipped_src[:shipped_src.index("def " + rename(f) + "(")]
        mangled.append("_" + re.findall(r"^class (\w+)", head, re.M)[-1] + rename(f))
    gold = {
        "source": {"source_file_suffix": rename_path(SOURCE_FILE), "functions": [rename(f) for f in FUNCTIONS] + mangled,
                   "functions_not_accepted_examples": [rename(f) for f in NOT_ACCEPTED]},
        "produced_by": "taskgen/z3/build.py from tracer/grad_copy_z3.py",
        "gaps_us": list(GAPS_US),
    }
    for t in TABLES:
        gold[t] = [dict(e, accepted=acc[t][k], graded=len(acc[t][k]) == 1) for e, k in zip(questions[t], q[t])]
    n_graded = sum(e["graded"] for t in TABLES for e in gold[t])
    assert n_graded == sum(QUESTIONS.values()), n_graded
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)
    json.dump({t: [list(k) + [v] for k, v in acc[t].items()] for t in acc},
              open(os.path.join(out, "tests", "gold_all_entries.json"), "w"))
    # reference solution: the solver, which derives the answers from /app only
    shutil.copytree(SOLVER, os.path.join(out, "solution", "solver"), ignore=shutil.ignore_patterns("__pycache__"))
    with open(os.path.join(out, "solution", "solve.py"), "w") as f:
        f.write('"""Reference solution: derives the answers from /app only (solver/solve.py)."""\n'
                "import os, runpy, sys\n"
                "sys.argv = sys.argv[:1]\n"
                'runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solver", "solve.py"), '
                'run_name="__main__")\n')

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

    # the shipped reference solution, run on a copy of the agent's files, must be accepted with every entry right
    with tempfile.TemporaryDirectory() as tmp:
        app = os.path.join(tmp, "app")
        shutil.copytree(data, app)
        subprocess.run([sys.executable, "-I", "-B", os.path.join(out, "solution", "solve.py")],
                       env=dict(os.environ, APP_DIR=app), check=True)
        res = subprocess.run([sys.executable, "-I", os.path.join(out, "tests", "grade.py")], capture_output=True,
                             text=True, env=dict(os.environ, ANSWER_PATH=os.path.join(app, "answer.json"),
                                                 GOLD_PATH=os.path.join(out, "tests", "gold.json")))
        res = json.loads(res.stdout)
        assert res["accepted"] and res["graded_right"] == res["graded_total"], res
        print("reference solution:", res["graded_right"], "/", res["graded_total"])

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
