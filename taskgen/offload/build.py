"""Build the Harbor task directory of task 3 (ZeRO stage 2, optimizer on the CPU, gradient accumulation) from a
real recorded run.

usage: build.py [--run runs/off3] [--out tasks/offload-divergence] [--no-disguise]

Inputs (all produced by real GPU runs, see repro/offload/ and tracer/):
    RUN/bug_plain/train.log                 log of "run A" (no recorder)
    RUN/bug_traced/train.log                log of "run B" (recorder attached)
    RUN/bug_traced/trace/rankN.trace.json   internal trace of run B (tracer/join.py)
    RUN/bug_traced/loaded_modules.json      which library modules the run loaded
    third_party/offload/deepspeed           the library copy WITH THE INJECTED BUG that the runs imported
                                            (repro/offload/make_patched.py; the public bug #5545 is fixed in it)

What the agent gets is derived mechanically, as in task 1 (taskgen/build_task.py), except that the trace is
given WHOLE (from the first operation the recorder saw to the end of the training loop): the first step matters
(see below). Only these fields are kept: seq, type, name, stream, event, t_us, t_submit_us, t_start_us, t_end_us,
kernels; no step markers, no buffer ids, no memory ranges, no code locations, no parameter names.

Gold (tests/gold.json) comes from tracer/replay_offload.py on the internal trace (it knows which memory every
operation touched and which parameter it was for):
    kept         per rank, step, micro-batch (not the last of the step), tensor: the gradient sum the rank keeps
                 for its part of the tensor after that micro-batch: "correct" | "wrong" | "unknown"
    handed_over  per rank, step, tensor: the gradient of the rank's part of the tensor that the optimizer used
    applied      per step, tensor: the whole gradient the optimizer used (all owning ranks)
Its method was checked against the real numbers of a separate validation run (RUN/bug_validate; DECISIONS.md).
The reference solution's model of PyTorch's memory pool (which staging buffers share memory) was checked against
the real addresses of the recording (build_dev/check_pool.py; DECISIONS.md).

An entry is graded only if
  (1) the replay gives the same definite value when two unordered operations are called "simultaneous" within 0,
      50 and 500 microseconds, and
  (2) the reference solution (solution/solve.py), which reads only what the agent gets, gives that same value
      for all three gaps.
The questions are a short list (QUESTIONS below), chosen as contrasts against simpler ideas of what happened
(IDEAS).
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
import replay_offload  # noqa: E402
from build_task import (EXTRA_RENAMES, FORBIDDEN, KEEP, SHIPPED_MODULES, TIME_KEYS,  # noqa: E402
                        neutral_train_script, strip_comments_and_docstrings, strip_recorder_blocks)

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
STATIC1 = os.path.join(ROOT, "taskgen", "static")  # task 1: Dockerfile, test.sh, solve.sh
GAPS_US = (0.0, 50.0, 500.0)
STATES = ("correct", "wrong", "unknown")
# graded entries per table, plus one entry per table (kept, handed_over) that the recording does not decide
QUESTIONS = {"kept": 5, "handed_over": 5, "applied": 2}
N_UNGRADED = {"kept": 1, "handed_over": 1}
QUESTION_SEED = 3
SOURCE_FILE = "deepspeed/runtime/zero/stage_1_and_2.py"
# The injected fault (version 3): accumulate_gradients() (a closure inside async_accumulate_grad_in_cpu_via_gpu)
# allocates a staging buffer per parameter on a stream of its own, adds the new gradient into it on the reduction
# stream and points the gradient's .data at it; async_accumulate_grad_in_cpu_via_gpu clears the gradient after the
# copy back to the host. Nothing protects the staging memory from being handed out again on the copy stream; it is
# released when the bucket's grads_in_ipg_bucket list is replaced (upstream code that holds the gradient tensors).
# Either function is taken. NOT taken: backward (where the copy stream waits for the compute stream once per
# micro-batch: not the missing wait) and average_tensor. Version 4 adds two changes that are not faults themselves:
# copy_grads_in_partition skips the per-parameter inf/nan check in fp32 (removes a host synchronisation at the last
# micro-batch), and set_norm_for_param_grad_in_gpu keeps a view of the staging memory for the norm, computed in
# step() (holds the last micro-batch's buffers until step() ends); the run clips gradients by the global norm.
FUNCTIONS = ("accumulate_gradients", "async_accumulate_grad_in_cpu_via_gpu")
PATCHED_PKG = os.path.join(ROOT, "third_party", "offload_v4b", "deepspeed")
# The instruction must describe the symptom only.
INSTRUCTION_MUST_NOT_MATCH = (r"\brac(e|es|y|ing)\b", r"synchroni", r"wait_stream", r"\bunordered\b", r"overlap",
                              r"\bstream", r"overwr", r"\bstale\b", r"in.place", r"bucket", r"scratch", r"pinned",
                              r"temp_grad", r"zero(e?s)\b", r"prefix", r"micro_step_id", r"staging", r"allocat",
                              r"caching", r"record_stream", r"\bfree(d|s|ing)\b", r"releas")


def idea_variants():
    """Simpler (wrong) ideas of what happened. Each is a set of switches of replay_offload.gold()."""
    return {
        "zeros_harmful": dict(zeros_harmless=False),  # misses that the first micro-batch adds zeros either way
        "no_carry": dict(carry=False),  # misses that a wrong sum is carried into the later micro-batches
    }


# Simpler (wrong) ideas of when staging buffers are released and which share memory: replacements for the reference
# solution's staging_memory() (same interface: the buckets in allocation order); s is the loaded solve.py.
def _one_by_one(s, buckets, pool, release_first):
    size = dict(s.model_parameters())
    out, prev = [], None
    for bucket, _ in buckets:
        for p in bucket:
            if release_first and prev is not None:
                pool.free(prev)
            where = pool.alloc(4 * size[p])
            if not release_first and prev is not None:
                pool.free(prev)
            out.append((where[0], where[1], 4 * size[p]))
            prev = where
    return out, 0, len(pool.segs)


def per_param(s, buckets, seg_order=None):
    """Released when the gradient attribute is cleared, i.e. before the next parameter's buffer is allocated
    (misses that grads_in_ipg_bucket still holds the gradient tensor)."""
    return _one_by_one(s, buckets, s.Pool(lambda si: si), release_first=True)


def after_next(s, buckets, seg_order=None):
    """Released only when the next parameter's buffer has been allocated (one buffer always kept alive)."""
    return _one_by_one(s, buckets, s.Pool(lambda si: si), release_first=False)


def first_fit(s, buckets, seg_order=None):
    """Right release points, but the pool hands out the free block with the lowest address that is large enough
    (not the smallest one)."""
    class FirstFit(s.Pool):
        def choose(self, size, pool):
            for si, (pl, blocks) in enumerate(self.segs):
                if pl == pool:
                    for bi, (off, sz, used) in enumerate(blocks):
                        if not used and sz >= size:
                            return ((0,), si, bi)
            return None
    real = s.Pool
    s.Pool = FirstFit
    try:
        return REAL_STAGING_MEMORY[0](buckets, seg_order)
    finally:
        s.Pool = real


def bucket_end_only(s, buckets, seg_order=None):
    """Version 3's rule everywhere: released at the end of the bucket, also at the last micro-batch of a step
    (misses that self.norm_for_param_grads keeps a view of each buffer until the end of step())."""
    return REAL_STAGING_MEMORY[0]([(b, False) for b, _ in buckets], seg_order)


def norm_view_until_next_step(s, buckets, seg_order=None):
    """The view kept for the norm holds the buffer until the next step's last micro-batch replaces it (misses that
    step() empties the dict at its end, reset_cpu_buffers)."""
    size = dict(s.model_parameters())
    pool = s.Pool((lambda si: si) if seg_order is None else (lambda si: seg_order.index(si)))
    out, view = [], {}
    for bucket, last in buckets:
        held = []
        for p in bucket:
            where = pool.alloc(4 * size[p])
            out.append((where[0], where[1], 4 * size[p]))
            if last:
                if p in view:
                    pool.free(view.pop(p))
                view[p] = where
            else:
                held.append(where)
        for where in held:
            pool.free(where)
    return out, pool.ties, len(pool.segs)


REAL_STAGING_MEMORY = [None]
MEMORY_IDEAS = {"per_param": per_param, "after_next": after_next, "first_fit": first_fit,
                "bucket_end_only": bucket_end_only, "norm_view_until_next_step": norm_view_until_next_step}


def no_late_read(s):
    """A replacement for the solution's simulate(): the copy back to the host is taken to read the sum right after
    the add (misses that a later copy can overwrite the sum between the two)."""
    real = s.simulate

    def sim(group, *a, **k):
        return real([(p, c, ad, ad, n and ad) for p, c, ad, f, n in group], *a, **k)
    return sim


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def choose(acc, ideas, keys, plan, n_ungraded, rng):
    """plan: a list of idea-name sets, one per graded entry: the entry is chosen among those that every idea of
    the set gets wrong (and, for an empty set, any graded entry), preferring different ranks and steps."""
    graded = [k for k in keys if len(acc[k]) == 1]
    out, used = [], collections.Counter()
    for want in plan:
        pool = [k for k in graded if k not in out and all(ideas[i].get(k) != acc[k][0] for i in want)]
        assert pool, want
        rng.shuffle(pool)
        pool.sort(key=lambda k: used[k[0]] + used[("s", k[1] if len(k) >= 3 else k[0])] + used[k[-1]])
        k = pool[0]
        out.append(k)
        used[k[0]] += 1
        used[("s", k[1] if len(k) >= 3 else k[0])] += 1
        used[k[-1]] += 1
    score = {k: sorted(i for i in ideas if ideas[i].get(k) != acc[k][0]) for k in out}
    undecided = [k for k in keys if len(acc[k]) == len(STATES)]
    rng.shuffle(undecided)
    out += undecided[:n_ungraded]
    rng.shuffle(out)
    return out, {k: score.get(k) for k in out}


# Per table, the ideas each graded entry must defeat (idea_variants(), MEMORY_IDEAS, "nothing_wrong", "no_late_read",
# "no_clipping"). Version 4 on recording off6: per_param (buffer taken as released when the gradient attribute is
# cleared) and after_next (version 2's rule) see overwrites where there were none; norm_view_until_next_step (the
# norm view taken to hold the last micro-batch's buffers until the next step) gets the next steps' memory wrong;
# bucket_end_only (the norm view missed) sees overwrites at the last micro-batch; no_clipping takes a tensor's update
# as right when all its parts are, although the clipping factor came from wrong sums. first_fit and no_late_read
# change nothing on off6.
PLAN = {
    "kept": [{"per_param", "after_next"}, {"norm_view_until_next_step"}, {"per_param"}, {"zeros_harmful"},
             {"nothing_wrong"}],
    "handed_over": [{"bucket_end_only"}, {"norm_view_until_next_step"}, {"per_param", "after_next"}, {"no_carry"},
                    {"per_param"}],
    "applied": [{"no_clipping"}, {"no_clipping"}],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "off6"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tasks", "offload-divergence"))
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

    # ---- library source (renamed), as in task 1
    pkg = os.path.abspath(args.lib)
    patched = open(os.path.join(pkg, "runtime", "zero", "stage_1_and_2.py")).read()
    assert "self.offload_copy_stream" in patched, "not the task-3 copy of the library"
    rec0 = open(os.path.join(args.run, "bug_traced", "trace", "rank0.recorder.json")).read()
    assert os.path.relpath(pkg, ROOT) + "/" in rec0 and "site-packages/deepspeed" not in rec0, \
        "the recording was not made with the library copy that is shipped"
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
        assert set(SHIPPED_MODULES) <= loaded, sorted(set(SHIPPED_MODULES) - loaded)
        json.dump(SHIPPED_MODULES, open(os.path.join(tmp, "modules.json"), "w"))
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
    train = strip_recorder_blocks(open(os.path.join(ROOT, "repro", "offload", "train.py")).read())
    open(os.path.join(data, "src", "train.py"), "w").write(
        train if args.no_disguise else neutral_train_script(rename(train)))
    shutil.copy2(os.path.join(ROOT, "repro", "offload", "model.py"), os.path.join(data, "src", "model.py"))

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
    accum = int(re.search(r"gradient_accumulation_steps=(\d+)", cfg[0]).group(1))
    n_steps = len(re.findall(r"^step \d+ ", open(os.path.join(args.run, "bug_traced", "train.log")).read(), re.M))

    # ---- traces: whole, internal fields and step markers removed
    stats = {}
    for rank in range(world):
        t = json.load(open(os.path.join(args.run, "bug_traced", "trace", f"rank{rank}.trace.json")))
        records = t["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        kept = [r for r in records if r["type"] != "step_begin"]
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
        stats[rank] = {"records": len(kept)}

    # ---- static files
    for rel, base in (("environment/Dockerfile", STATIC1), ("tests/test.sh", STATIC1), ("solution/solve.sh", STATIC1),
                      ("task.toml", STATIC), ("tests/grade.py", STATIC)):
        shutil.copy2(os.path.join(base, rel), os.path.join(out, rel))
    sys.path.insert(0, os.path.join(ROOT, "repro", "offload"))
    from model import TinyLM
    names = [n for n, _ in TinyLM().named_parameters()]
    numel = {n: p.numel() for n, p in TinyLM().named_parameters()}
    n_listed = sum(QUESTIONS.values()) + sum(N_UNGRADED.values())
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
    fill = {"@NTENSORS@": len(names), "@NQUESTIONS@": n_listed, "@ACCUM@": accum, "@LASTMICRO@": accum - 1,
            "@HARDWARE@": hardware}
    for src, dst in ((os.path.join(STATIC, "instruction.md"), os.path.join(out, "instruction.md")),
                     (os.path.join(STATIC, "trace_docs", "README.md"), os.path.join(data, "trace", "README.md")),
                     (os.path.join(STATIC, "solution", "solve.py"), os.path.join(out, "solution", "solve.py"))):
        text = open(src).read()
        for a, b in fill.items():
            text = text.replace(a, str(b))
        text = rename(text)
        assert not re.search(r"@[A-Z]+@", text), f"placeholder left in {dst}"
        open(dst, "w").write(text)

    # ---- gold from the replay, for every gap and every idea
    os.environ["APP_DIR"] = data
    solver = load_module(os.path.join(out, "solution", "solve.py"), "solve_offload")
    parts = solver.partition_slices(world)
    owned = {r: {p: (a, a + k) for p, (a, k) in parts[r].items()} for r in range(world)}
    reps = {g: replay_offload.load_dir(os.path.join(args.run, "bug_traced", "trace"), g) for g in GAPS_US}
    n_micro = n_steps * accum

    log_b = open(os.path.join(args.run, "bug_traced", "train.log")).read()
    clip = float(re.search(r"gradient_clipping=([0-9.]+)", cfg[1]).group(1))
    logged_norm = [float(x) for x in re.findall(r"^step \d+ .*grad_norm ([0-9.]+)", log_b, re.M)]
    assert len(logged_norm) == n_steps

    def tables(g, clipping=True, **switches):
        kept, handed, norms = {}, {}, {}
        for r in range(world):
            k, h, n = replay_offload.gold(reps[g][r][0], numel, owned[r], accum, n_micro, with_norms=True, **switches)
            kept.update({(r,) + key: v for key, v in k.items()})
            handed.update({(r,) + key: v for key, v in h.items()})
            norms.update({(r,) + key: v for key, v in n.items()})
        applied = replay_offload.applied_with_clipping(handed, norms if clipping else {}, names, world, n_steps,
                                                       logged_norm, clip if clipping else 0.0)
        return {"kept": kept, "handed_over": handed, "applied": applied}

    replay = {g: tables(g) for g in GAPS_US}
    ref = {}
    for g in GAPS_US:
        k, h, a = solver.solve(g)
        ref[g] = {"kept": k, "handed_over": h, "applied": a}
    ideas = {i: tables(GAPS_US[1], **sw) for i, sw in idea_variants().items()}
    # misses that the library clips with a global norm made of every rank's sums
    ideas["no_clipping"] = tables(GAPS_US[1], clipping=False)
    # an idea of a lazy reader: nothing is wrong
    ideas["nothing_wrong"] = {t: {k: "correct" for k in replay[GAPS_US[1]][t]} for t in replay[GAPS_US[1]]}
    # wrong ideas of when staging buffers are released, worked through by the reference solution
    real_memory = solver.staging_memory
    REAL_STAGING_MEMORY[0] = real_memory
    for name, fn in MEMORY_IDEAS.items():
        solver.staging_memory = lambda seq, seg_order=None, fn=fn: fn(solver, seq, seg_order)
        k, h, a = solver.solve(GAPS_US[1])
        ideas[name] = {"kept": k, "handed_over": h, "applied": a}
    solver.staging_memory = real_memory
    real_sim = solver.simulate
    solver.simulate = no_late_read(solver)
    k, h, a = solver.solve(GAPS_US[1])
    ideas["no_late_read"] = {"kept": k, "handed_over": h, "applied": a}
    solver.simulate = real_sim

    # the one order of a module's two parameters that the trace cannot rule out: entries that depend on it are
    # not graded
    k, h, a = solver.solve(GAPS_US[1], norm_weight_first=False)
    swapped = {"kept": k, "handed_over": h, "applied": a}
    acc, cmp = {}, collections.Counter()
    contra = []
    order_dependent = collections.Counter()
    for t in ("kept", "handed_over", "applied"):
        acc[t] = {}
        for key in replay[GAPS_US[0]][t]:
            vals = [replay[g][t][key] for g in GAPS_US] + [ref[g][t].get(key) for g in GAPS_US]
            if swapped[t].get(key) != vals[0]:
                order_dependent[t] += 1
                vals.append(swapped[t].get(key))
            acc[t][key] = [vals[0]] if len(set(vals)) == 1 and vals[0] != "unknown" else list(STATES)
            for g in GAPS_US:
                a, b = replay[g][t][key], ref[g][t].get(key)
                cmp["agree" if a == b else "contradiction" if "unknown" not in (a, b) else "one_unknown"] += 1
                if a != b and "unknown" not in (a, b):
                    contra.append([t, g, key, a, b])
        assert set(ref[GAPS_US[0]][t]) == set(acc[t]), t

    # ---- how the simpler ideas do (printed for the authors)
    for t in ("kept", "handed_over", "applied"):
        dec = {k: v[0] for k, v in acc[t].items() if len(v) == 1}
        vals = collections.Counter(dec.values())
        print(f"{t}: decided {len(dec)} {dict(vals)} undecided {len(acc[t]) - len(dec)} order-dependent {order_dependent[t]}")
        for i in sorted(ideas):
            bad = [k for k, v in dec.items() if ideas[i][t].get(k) != v]
            print(f"    idea {i:16s} wrong on {len(bad)}: gold " +
                  str(dict(collections.Counter(dec[k] for k in bad))) + " ; with per_param also wrong: " +
                  str(sum(ideas["per_param"][t].get(k) != dec[k] for k in bad)))
    print("replay vs reference:", dict(cmp), "contradictions:", contra[:3])
    # ---- questions
    rng = random.Random(QUESTION_SEED)
    q, notes = {}, {}
    for t in ("kept", "handed_over", "applied"):
        keys = sorted(acc[t])
        assert len(PLAN[t]) == QUESTIONS[t]
        q[t], notes[t] = choose(acc[t], {i: ideas[i][t] for i in ideas}, keys, PLAN[t], N_UNGRADED.get(t, 0), rng)
    questions = {
        "kept": [{"rank": r, "step": s, "micro_batch": m, "tensor": n} for r, s, m, n in q["kept"]],
        "handed_over": [{"rank": r, "step": s, "tensor": n} for r, s, n in q["handed_over"]],
        "applied": [{"step": s, "tensor": n} for s, n in q["applied"]],
    }
    with open(os.path.join(data, "questions.json"), "w") as f:
        f.write("{\n" + ",\n".join(' "%s": [\n%s\n ]' % (k, ",\n".join("  " + json.dumps(x) for x in v))
                                    for k, v in questions.items()) + "\n}\n")
    assert json.load(open(os.path.join(data, "questions.json"))) == questions
    gold = {
        "source": {"source_file_suffix": rename_path(SOURCE_FILE), "functions": [rename(f) for f in FUNCTIONS],
                   "functions_not_accepted_examples": [rename("backward"), rename("average_tensor")]},
        "produced_by": "taskgen/offload/build.py from tracer/replay_offload.py",
        "gaps_us": list(GAPS_US),
    }
    for t in questions:
        gold[t] = [dict(e, accepted=acc[t][k], graded=len(acc[t][k]) == 1) for e, k in zip(questions[t], q[t])]
    n_graded = sum(e["graded"] for t in questions for e in gold[t])
    assert n_graded == sum(QUESTIONS.values()), n_graded
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)
    json.dump({t: [list(k) + [v] for k, v in acc[t].items()] for t in acc},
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

    idea_hits = {i: {t: sum(ideas[i][t][k] == acc[t][k][0] for k in acc[t] if len(acc[t][k]) == 1)
                     for t in acc} for i in ideas}
    print(json.dumps({
        "task_dir": os.path.relpath(out, ROOT), "library_py_files": n_py, "per_rank": stats,
        "entries": {t: count(t) for t in acc},
        "graded_entries_each_idea_gets_right": idea_hits,
        "questions": {t: [[list(k), acc[t][k][0] if len(acc[t][k]) == 1 else "?", notes[t][k]] for k in q[t]]
                      for t in q},
        "reference_solution_vs_replay": dict(cmp), "contradictions": contra[:20],
        "entries_depending_on_layernorm_order (not graded)": dict(order_dependent),
        "source": gold["source"]}, indent=1, default=str))
    assert not contra, "reference solution and replay contradict each other"


if __name__ == "__main__":
    main()
