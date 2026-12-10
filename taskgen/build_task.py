"""Build the Harbor task directory from a real recorded run.

usage: build_task.py [--run runs/v5] [--out tasks/silent-divergence] [--no-disguise]

Inputs (all produced by real GPU runs, see repro/ and tracer/):
    RUN/buggy_plain/train.log                log of "run A" (no recorder)
    RUN/buggy_traced/train.log               log of "run B" (recorder attached)
    RUN/buggy_traced/trace/rankN.trace.json  internal trace of run B (tracer/join.py)
    RUN/buggy_traced/loaded_modules.json     which library modules the run loaded
    third_party/injected/deepspeed           the library copy WITH THE INJECTED BUG that the runs imported
                                             (deepspeed 0.14.2 + repro/injected_bug.patch, made by
                                             repro/make_patched.py; the public bug #5545 is fixed in it)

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
choose_questions(): 50 graded ones from every rank and every complete step, plus a few that the recording does
not decide). For a "wrong" applied entry the answer must also name two exact sets of ranks: those that
handed over something corrupted, and those that kept, for their part of the tensor, something other than the
output of the all_reduce. Entries of steps that are not completely in the trace are mixed in (expected answer
"not_recorded"), so that the list does not tell which steps are complete. An entry is graded only if
  (1) it gets the same definite state when two unordered operations are called "simultaneous" within
      0, 50 and 500 microseconds (so it does not depend on where exactly one draws that line), and
  (2) it does not depend on which of a module's two parameters gets its gradient first, as far as the
      trace given to the agent cannot tell (see undecidable_orders()).

Last step of the build: the reference solution, which reads only what the agent gets, is run for all
three gaps and compared with tracer/replay.py entry by entry.
"""
import argparse
import collections
import ast
import importlib.util
import io
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "tracer"))
sys.path.insert(0, os.path.join(ROOT, "taskgen"))
from replay import applied as applied_replay, classify as classify_replay, partition_slices, replay_rank  # noqa: E402

STATIC = os.path.join(ROOT, "taskgen", "static")
CUT_STEP = 1  # the given trace starts inside this training step
CUT_AFTER_HANDOFF = (5, 17, 11, 24)  # per rank: the file starts right after this bucket hand-off of CUT_STEP
GAPS_US = (0.0, 50.0, 500.0)
# The questions (choose_questions). Graded: per rank 9 handed_over entries of complete steps (5 + 4 of the two
# definite values) and 1 of a step that is not completely in the trace; 3 "correct" and 5 "wrong" applied
# entries (the wrong ones with the exact set of ranks at fault) and 2 of steps that are not completely in the
# trace.  4 * 10 + 10 = 50 graded entries.  Not graded: 1 undecided entry per rank and 2 for applied.
# handed_over, per rank: (intact, corrupted) entries asked, plus one undecided and one not-recorded entry.
# The numbers follow what the recording of version 5 has: rank 0 never hands over anything that is definitely
# corrupted; on rank 3 a single entry is definitely intact for a tensor that is not always intact; the only
# tensor whose applied gradient is correct in some steps and wrong in others is tok.weight.
H_QUOTA = ((4, 0), (4, 4), (4, 4), (1, 7))
APPLIED_CORRECT, APPLIED_WRONG, APPLIED_NOT_RECORDED, APPLIED_UNDECIDED = 2, 12, 4, 2
N_LISTED = sum(a + b + 2 for a, b in H_QUOTA) + APPLIED_CORRECT + APPLIED_WRONG + APPLIED_NOT_RECORDED \
    + APPLIED_UNDECIDED
QUESTION_SEED = 4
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
# Task version 5: the library is the copy with the INJECTED bug (repro/make_patched.py). The faulty behaviour
# starts where the collective is issued without anything waiting for it (allreduce_bucket) and where the only
# wait is done, on the wrong stream and too late (_limit_pending_collectives). Also taken: the callers that go
# on right after the collective, and the two functions that use the data before it is there. NOT taken:
# average_tensor - in this version it contains both stream waits and is correct as it stands (it is where the
# public bug #5545 was).
FUNCTIONS = ("allreduce_bucket", "_limit_pending_collectives", "allreduce_and_copy_with_multiple_ranks",
             "allreduce_and_scatter", "reduce_ipg_grads", "reduce_independent_p_g_buckets_and_remove_grads")
PATCHED_PKG = os.path.join(ROOT, "third_party", "injected", "deepspeed")
# The library modules that are shipped (original names): what the training run goes through. The other
# ~440 modules the package loads on import (inference, model implementations, other optimizers, ...) have
# nothing to do with the run and make the library easy to recognise.
SHIPPED_MODULES = """
deepspeed deepspeed.constants deepspeed.git_version_info deepspeed.pydantic_v1
deepspeed.accelerator deepspeed.accelerator.abstract_accelerator deepspeed.accelerator.cuda_accelerator
deepspeed.accelerator.real_accelerator
deepspeed.comm deepspeed.comm.backend deepspeed.comm.comm deepspeed.comm.config deepspeed.comm.constants
deepspeed.comm.reduce_op deepspeed.comm.torch deepspeed.comm.utils
deepspeed.runtime deepspeed.runtime.base_optimizer deepspeed.runtime.config deepspeed.runtime.config_utils
deepspeed.runtime.constants deepspeed.runtime.engine deepspeed.runtime.utils
deepspeed.runtime.fp16 deepspeed.runtime.fp16.loss_scaler
deepspeed.runtime.zero deepspeed.runtime.zero.config deepspeed.runtime.zero.offload_config
deepspeed.runtime.zero.stage_1_and_2 deepspeed.runtime.zero.utils
deepspeed.utils deepspeed.utils.bwc deepspeed.utils.comms_logging deepspeed.utils.debug
deepspeed.utils.exceptions deepspeed.utils.groups deepspeed.utils.logging deepspeed.utils.nvtx
deepspeed.utils.tensor_fragment deepspeed.utils.timer deepspeed.utils.types
""".split()
# Names that taskgen/disguise.py leaves and that still point at the original library (found by an independent
# audit of the built task). Applied to the shipped library files after the renaming, as whole-word regular
# expressions. The shipped source is only read, never run, but it must still parse (checked).
EXTRA_RENAMES = [
    (r"intel_extension_for_fleetrain", "vendor_extension"),
    (r"MiCS_Optimizer", "GroupedShardOptimizer"), (r"MiCS_Init", "GroupedShardInit"), (r"\bMiCS\b", "GroupedShard"),
    (r"\bmics_", "grouped_"), (r"\bMICS_", "GROUPED_"), (r"\bmics\b", "grouped"),
    (r"Onebit", "Compressed"), (r"ONEBIT", "COMPRESSED"), (r"onebit", "compressed"),
    (r"ZeroOne", "Ternary"), (r"ZERO_ONE", "TERNARY"), (r"zero_one", "ternary"), (r"zoadam", "tadam"),
    (r"_z3_", "_od_"), (r"\bz3_", "od_"), (r"\bZ3_", "OD_"),
    (r"stage3", "ondemand"), (r"Stage3", "Ondemand"), (r"STAGE3", "ONDEMAND"),
    (r"hpz", "tier"), (r"HPZ", "TIER"),
    (r"Shard3?-Offload", "host-memory mode"), (r"Shard-Infinity", "disk mode"),
    (r"_mics_", "_grouped_"), (r"in_dlts", "in_batch_service"), (r"in_aml", "in_managed_cluster"),
    (r"AzureML", "cluster"), (r"AZUREML\w*", "CLUSTER_ENV"), (r"Azure ML's", "the cluster's"), (r"\bAzure\b", "cluster"),
    (r"DL[TW]S_\w+", "CLUSTER_JOB_ID"),
    (r"\[sd\]", "[extras]"), (r"\(link removed\)", ""),
    (r"Nebula", "Snapshot"), (r"nebula", "snapshot"), (r"NEBULA", "SNAPSHOT"),
    (r"Megatron", "upstream"), (r"megatron", "upstream"),
]
# Strings that must not appear anywhere in what the agent sees.
FORBIDDEN = [os.environ.get("USER", "\0"), "/u/", "/home/", "site-packages", "affogato", "lynx", "cheetah", "jaguar",
             "cmikeh2", "lekurile", "AZUREML", "DLTS", "DLWS", "MiCS", "Onebit", "z3_", "stage3", "hpz",
             "link removed", "No sleeps", "dlts", "AzureML", "mics"]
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


def strip_comments_and_docstrings(src):
    """The same program without comments and docstrings. Checked: the syntax tree is unchanged apart from the
    docstrings."""
    def col(line, byte_offset):  # ast counts bytes, str slicing counts characters
        return len(line.encode()[:byte_offset].decode())

    def without_docstrings(tree, spans=None):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    if spans is not None:
                        spans.append((body[0], len(body) == 1 and not isinstance(node, ast.Module)))
                    node.body = body[1:] or ([] if isinstance(node, ast.Module) else [ast.Pass()])
        return ast.dump(tree)

    lines = src.splitlines(keepends=True)
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            row, c = tok.start
            lines[row - 1] = lines[row - 1][:c].rstrip() + "\n"
    spans = []
    want = without_docstrings(ast.parse(src), spans)
    for e, only in sorted(spans, key=lambda x: -x[0].lineno):
        first, last = lines[e.lineno - 1], lines[e.end_lineno - 1]
        new = first[:col(first, e.col_offset)] + ("pass" if only else "") + last[col(last, e.end_col_offset):]
        lines[e.lineno - 1:e.end_lineno] = [new if new.strip() else "\n"] + ["\n"] * (e.end_lineno - e.lineno)
    inside_string = set()  # lines inside a string that spans several lines: left exactly as they are
    for tok in tokenize.generate_tokens(io.StringIO("".join(lines)).readline):
        if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
            inside_string |= set(range(tok.start[0] - 1, tok.end[0]))
    out, blank = [], 0
    for i, line in enumerate(lines):
        if i in inside_string:
            out.append(line)
            blank = 0
            continue
        blank = blank + 1 if not line.strip() else 0
        if blank <= 2 and (out or line.strip()):
            out.append(line if line.strip() else "\n")
    text = "".join(out).rstrip("\n") + "\n"
    assert ast.dump(ast.parse(text)) == want, "removing comments changed the program"
    return text


def neutral_train_script(text):
    """The training script as shipped: the renamed script with a neutral header and option names that do not
    echo the library's original option names. Nothing that is executed changes."""
    head, rest = text.split('"""', 2)[1:]
    assert head.startswith("Train a small Transformer") and "No sleeps" in head
    text = '"""Train a small Transformer language model on several GPUs (one process per GPU, torchrun)."""' + rest
    for a, b, n in (('"--overlap"', '"--async-sync"', 1), ("args.overlap", "args.async_sync", 2),
                    ('"--bucket"', '"--chunk"', 1), ("args.bucket", "args.chunk", 2)):
        assert text.count(a) == n, (a, text.count(a))
        text = text.replace(a, b)
    return re.sub(r"\n{4,}", "\n\n\n", text)


def accepted_answers(states_per_gap, all_states):
    if len(set(states_per_gap)) != 1 or states_per_gap[0] == "unknown":
        return list(all_states)  # not graded
    return [states_per_gap[0]]


def choose_questions(acc_h, acc_a, bad_ranks, names, world, steps, all_steps):
    """acc_h[(rank, step, name)] / acc_a[(step, name)] = accepted values (one = decided, three = undecided);
    bad_ranks[(step, name)] = (ranks that handed over something corrupted, ranks that kept something other
    than the output of the all_reduce), or None if that is not decided for all ranks. Deterministic. -> (handed_over questions, applied questions) as key tuples.

    A decided entry is only eligible if its tensor is not the same in every decided entry of its table (a
    tensor that is always intact tells nothing). The picks are spread over the steps and over different
    tensors; the "wrong" applied entries are picked so that the sets of ranks at fault differ as far as
    possible. Entries of steps that are not completely in the trace (expected answer "not_recorded") are
    mixed in, so that the list does not tell which steps are complete."""
    rng = random.Random(QUESTION_SEED)
    missing = [s for s in all_steps if s not in steps]
    assert len(missing) >= 2, "need at least two steps that are not completely in the trace"

    def varying(acc):
        seen = {}
        for key, a in acc.items():
            if len(a) == 1:
                seen.setdefault(key[-1], set()).add(a[0])
        return {n for n, v in seen.items() if len(v) == 2}

    def pick(pool, k, used_steps, used_names, extra=lambda key: 0):
        """k keys from pool, each time one whose step and tensor have been used least so far"""
        pool = sorted(pool)
        rng.shuffle(pool)
        out = []
        for _ in range(k):
            assert pool, "not enough entries to choose from"
            best = min(pool, key=lambda key: (extra(key), used_steps.get(key[-2], 0), used_names.get(key[-1], 0)))
            pool.remove(best)
            out.append(best)
            used_steps[best[-2]] = used_steps.get(best[-2], 0) + 1
            used_names[best[-1]] = used_names.get(best[-1], 0) + 1
        return out

    var_h, var_a = varying(acc_h), varying(acc_a)
    q_h, q_a, used_names = [], [], {}
    for r in range(world):
        used_steps = {}
        for state, k in zip(("intact", "corrupted"), H_QUOTA[r]):
            q_h += pick([key for key, a in acc_h.items() if key[0] == r and a == [state] and key[2] in var_h], k,
                        used_steps, used_names)
        q_h += pick([key for key, a in acc_h.items() if key[0] == r and len(a) == 3], 1, used_steps, used_names)
        # a step that is not completely in the trace: the last such step for most ranks (part of it IS in the
        # file), an earlier one for one rank
        s = missing[-1] if r != world // 2 else missing[0]
        q_h += pick([(r, s, n) for n in sorted(var_h)], 1, {}, used_names)
    used_steps, used_names, used_sets, used_kinds = {}, {}, {}, {}
    q_a += pick([key for key, a in acc_a.items() if a == ["correct"] and key[1] in var_a], APPLIED_CORRECT,
                used_steps, used_names)
    for _ in range(APPLIED_WRONG):
        # first spread over the kinds (only inputs bad / only outputs bad / both), then over the sets
        kind = lambda key: (bool(bad_ranks[key][0]), bool(bad_ranks[key][1]))  # noqa: E731
        got = pick([key for key, a in acc_a.items() if a == ["wrong"] and bad_ranks[key] and key not in q_a], 1,
                   used_steps, used_names,
                   extra=lambda key: (used_kinds.get(kind(key), 0), used_sets.get(str(bad_ranks[key]), 0)))
        used_kinds[kind(got[0])] = used_kinds.get(kind(got[0]), 0) + 1
        used_sets[str(bad_ranks[got[0]])] = used_sets.get(str(bad_ranks[got[0]]), 0) + 1
        q_a += got
    q_a += pick([key for key, a in acc_a.items() if len(a) == 3], APPLIED_UNDECIDED, used_steps, used_names)
    for i in range(APPLIED_NOT_RECORDED):
        # (few tensors vary in the applied table, so the tensors of the other table are used as well)
        q_a += pick([(missing[-1 - i % len(missing)], n) for n in sorted(var_a | var_h)
                     if (missing[-1 - i % len(missing)], n) not in q_a], 1, {}, used_names)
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
    gradient first (the feed-forward Linear layers / all LayerNorms / the attention input projection / the
    attention output projection), and that the
    trace given to the agent does NOT rule out (the number of gradient copies per bucket and the
    operations of every reduction still match). -> [(switches, handed, applied)]"""
    out = []
    for flags in itertools.product((True, False), repeat=4):
        if all(flags):
            continue
        kw = dict(zip(("linear_bias_first", "norm_weight_first", "in_proj_bias_first", "out_proj_bias_first"), flags))
        try:
            handed, applied, kept = solver.solve(with_kept=True, order=solver.backward_order(**kw))
        except AssertionError:
            continue  # the trace contradicts this order
        if sorted(applied) != steps:
            continue  # with this order the number of buckets per step does not fit the trace
        out.append((kw, handed, applied, kept))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v5"))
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
    pkg = PATCHED_PKG  # made by repro/make_patched.py; the recording job imported exactly this copy
    assert "pending_collectives" in open(os.path.join(pkg, "runtime", "zero", "stage_1_and_2.py")).read()
    rec0 = open(os.path.join(args.run, "buggy_traced", "trace", "rank0.recorder.json")).read()
    assert "third_party/injected/deepspeed" in rec0 and "site-packages/deepspeed" not in rec0, \
        "the recording was not made with the library copy that is shipped"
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
        loaded = set(json.load(open(modules)))
        assert set(SHIPPED_MODULES) <= loaded, sorted(set(SHIPPED_MODULES) - loaded)
        loaded = SHIPPED_MODULES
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
        for dirpath, _, filenames in os.walk(os.path.join(data, "src")):
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                text = open(path).read()
                for pattern, new in EXTRA_RENAMES:
                    text = re.sub(pattern, new, text)
                text = strip_comments_and_docstrings(text)
                open(path, "w").write(text)
        # kept with the task, outside what the agent sees
        open(os.path.join(out, "NOTICE_upstream.txt"), "w").write(disguise.upstream_notice())
    n_py = sum(fn.endswith(".py") for _, _, fns in os.walk(os.path.join(data, "src")) for fn in fns)
    train = strip_recorder_blocks(open(os.path.join(ROOT, "repro", "train.py")).read())
    open(os.path.join(data, "src", "train.py"), "w").write(
        train if args.no_disguise else neutral_train_script(rename(train)))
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
        event_ids = {}  # the recorder's event numbers count through the whole run -> renumbered per file
        n_before_cut = 0
        with open(os.path.join(data, "trace", f"rank{rank}.jsonl"), "w") as f:
            for seq, r in enumerate(kept):
                o = {k: r[k] for k in KEEP[r["type"]]}
                o["seq"] = seq
                if "event" in o:
                    # a wait can refer to an event that was recorded before the cut (a collective that was
                    # still in flight): it gets a number of its own; trace/README.md says so
                    n_before_cut += r["type"] != "event_record" and o["event"] not in event_ids
                    o["event"] = event_ids.setdefault(o["event"], len(event_ids))
                for k in TIME_KEYS:
                    if k in o:
                        o[k] = round(o[k] - t0, 1)
                f.write(json.dumps(o) + "\n")
        stats[rank] = {"records_total": len(records), "records_given": len(kept),
                       "starts_after_handoff": CUT_AFTER_HANDOFF[rank],
                       "waits_for_events_recorded_before_the_cut": n_before_cut}
    # Operations that have nothing to do with the reduction wrote memory that a reduction still used
    # (freed memory handed out again). The agent's files cannot show that, so such a run is not used.
    assert not foreign, f"unrelated operations wrote memory that a reduction still used: {foreign}"
    steps = sorted(s for s in reps[GAPS_US[0]][0] if s > CUT_STEP)
    assert all(sorted(s for s in reps[g][r] if s > CUT_STEP) == steps for g in GAPS_US for r in range(world))

    handed = {g: {r: {s: {n: x["state"] for n, x in classify_replay(reps[g][r][s]).items()} for s in steps}
                  for r in range(world)} for g in GAPS_US}
    applied_full = {g: {s: applied_replay({r: reps[g][r][s] for r in range(world)}, slices) for s in steps}
                    for g in GAPS_US}
    applied = {g: {s: {n: x["state"] for n, x in applied_full[g][s].items()} for s in steps} for g in GAPS_US}
    # per owning rank: did it keep the output of the right all_reduce ("result"), or "other", or "unknown"
    kept = {g: {s: {n: x["kept"] for n, x in applied_full[g][s].items()} for s in steps} for g in GAPS_US}

    # ---- static files
    for rel in ("task.toml", "environment/Dockerfile", "tests/test.sh", "tests/grade.py", "solution/solve.sh"):
        shutil.copy2(os.path.join(STATIC, rel), os.path.join(out, rel))
    assert world == 4
    fill = {"@NTENSORS@": len(names), "@NQUESTIONS@": N_LISTED}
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
    ref_handed, ref_applied, ref_kept = solver.solve(with_kept=True)
    order_dependent = {"handed_over": set(), "applied": set(), "kept": set()}
    for _, h, a, k in alternatives:
        for s in steps:
            order_dependent["kept"] |= {(s, n) for n in names if k[s][n] != ref_kept[s][n]}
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
    # the ranks at fault for an applied gradient, as two sets; a set is decided only if it is decided for
    # every rank: (input) the rank handed over something corrupted, (output) the rank kept, for its part of the
    # tensor, something other than the output of the right all_reduce
    bad_in = {(s, n): ([r for r in range(world) if acc_h[(r, s, n)] == ["corrupted"]]
                       if all(len(acc_h[(r, s, n)]) == 1 for r in range(world)) else None)
              for s in steps for n in names}

    def output_set(s, n):
        per_gap = [kept[g][s][n] for g in GAPS_US]
        if (s, n) in order_dependent["kept"] or any(k != per_gap[0] for k in per_gap) \
                or "unknown" in per_gap[0].values():
            return None
        return sorted(r for r, v in per_gap[0].items() if v == "other")

    bad_out = {(s, n): output_set(s, n) for s in steps for n in names}
    bad_ranks = {key: ((bad_in[key], bad_out[key]) if bad_in[key] is not None and bad_out[key] is not None
                       else None) for key in bad_in}
    for key, a in acc_a.items():
        if bad_ranks[key] is not None:  # what the ranks handed over / kept and what was applied must fit together
            at_fault = bad_ranks[key][0] or bad_ranks[key][1]
            assert a in (["wrong"], list(A_STATES)) if at_fault else a == ["correct"], (key, a, bad_ranks[key])
    all_steps = list(range(len(re.findall(r"^step \d+ ", open(os.path.join(data, "logs", "run_b.log")).read(), re.M))))
    assert all_steps[-1] == steps[-1] and set(steps) < set(all_steps), (all_steps, steps)
    if os.environ.get("BUILD_DEBUG"):
        c = collections.Counter((r, "?" if len(a) == 3 else a[0]) for (r, s, n), a in acc_h.items())
        print("handed_over per rank:", sorted(c.items()), file=sys.stderr)
        c = collections.Counter((s, "?" if len(a) == 3 else a[0]) for (s, n), a in acc_a.items())
        print("applied per step:", sorted(c.items()), file=sys.stderr)
        c = collections.Counter(str(bad_ranks[k]) for k, a in acc_a.items() if a == ["wrong"])
        print("wrong applied, (inputs, outputs):", sorted(c.items(), key=lambda x: -x[1]), file=sys.stderr)
        print("order dependent:", {k: len(v) for k, v in order_dependent.items()},
              [kw for kw, _, _, _ in alternatives], file=sys.stderr)
        c = collections.Counter(v for g in GAPS_US for s in steps for n in names for v in kept[g][s][n].values())
        print("kept:", dict(c), file=sys.stderr)
        import pickle
        pickle.dump((acc_h, acc_a, bad_ranks, names, world, steps, all_steps), open(os.environ["BUILD_DEBUG"], "wb"))
    q_h, q_a = choose_questions(acc_h, acc_a, bad_ranks, names, world, steps, all_steps)
    questions = {"handed_over": [{"rank": r, "step": s, "tensor": n} for r, s, n in q_h],
                 "applied": [{"step": s, "tensor": n} for s, n in q_a]}
    assert len(q_h) + len(q_a) == N_LISTED and len(set(q_h)) == len(q_h) and len(set(q_a)) == len(q_a)
    with open(os.path.join(data, "questions.json"), "w") as f:
        f.write("{\n" + ",\n".join(' "%s": [\n%s\n ]' % (k, ",\n".join("  " + json.dumps(q) for q in v))
                                    for k, v in questions.items()) + "\n}\n")
    assert json.load(open(os.path.join(data, "questions.json"))) == questions

    def gold_entry(q, acc, key):
        if q["step"] not in steps:
            return dict(q, accepted=["not_recorded"], graded=True)
        e = dict(q, accepted=acc[key], graded=len(acc[key]) == 1)
        if "rank" not in q and acc[key] == ["wrong"]:
            e["bad_input_ranks"], e["bad_output_ranks"] = bad_ranks[key]
        return e

    gold = {
        "source": {"source_file_suffix": rename_path(SOURCE_FILE), "functions": [rename(f) for f in FUNCTIONS],
                   # not used by the grader; for taskgen/test_grader.py: where the public bug was, and a caller
                   "functions_not_accepted_examples": [rename("average_tensor"), rename("backward")]},
        "handed_over": [gold_entry(q, acc_h, k) for q, k in zip(questions["handed_over"], q_h)],
        "applied": [gold_entry(q, acc_a, k) for q, k in zip(questions["applied"], q_a)],
        "complete_steps": steps,
        "all_steps": all_steps,
        "produced_by": "taskgen/build_task.py from tracer/replay.py",
        "gaps_us": list(GAPS_US),
    }
    n_graded = sum(q["graded"] for k in ("handed_over", "applied") for q in gold[k])
    assert n_graded == 50, n_graded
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
        h, a, k = solver.solve(gap_us=g, with_kept=True)
        for s in steps:
            for n in names:
                cmp["entries"] += 1
                cmp["agree"] += k[s][n] == kept[g][s][n]
                if k[s][n] != kept[g][s][n]:
                    cmp["disagreements"].append(["kept", g, s, n, kept[g][s][n], k[s][n]])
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
    def show(q):
        v = "?" if not q["graded"] else q["accepted"][0] + (
            " in%s out%s" % (q["bad_input_ranks"], q["bad_output_ranks"]) if "bad_input_ranks" in q else "")
        return f"{q['step']}:{q['tensor']}={v}"

    per = {}
    for q in gold["handed_over"]:
        per.setdefault(f"rank {q['rank']}", []).append(show(q))
    per["applied"] = [show(q) for q in gold["applied"]]
    sets = {}
    for key, b in bad_ranks.items():
        if b is not None:
            sets[str(b)] = sets.get(str(b), 0) + 1
    kinds = {}
    for key, b in bad_ranks.items():
        if b is not None and acc_a[key] == ["wrong"]:
            kk = "only inputs" if not b[1] else "only outputs" if not b[0] else "both"
            kinds[kk] = kinds.get(kk, 0) + 1
    print(json.dumps({
        "task_dir": os.path.relpath(out, ROOT), "library_py_files": n_py, "per_rank": stats, "steps": steps,
        "all_entries_handed_over": count(acc_h.values(), H_STATES),
        "all_entries_applied": count(acc_a.values(), A_STATES),
        "asked_handed_over": count([q["accepted"] if q["graded"] else H_STATES for q in gold["handed_over"]], H_STATES),
        "asked_applied": count([q["accepted"] if q["graded"] else A_STATES for q in gold["applied"]], A_STATES),
        "sets_of_ranks_at_fault_over_all_decided_applied_entries (inputs, outputs)": sets,
        "decided_wrong_applied_entries_by_kind": kinds,
        "questions": per,
        "orders_the_trace_cannot_rule_out": [kw for kw, _, _, _ in alternatives],
        "entries_not_graded_because_they_depend_on_such_an_order": {k: len(v) for k, v in order_dependent.items()},
        "overview (I intact, C corrupted / correct, W wrong, ? not graded)": overview,
        "source": gold["source"],
        "reference_solution_vs_replay": cmp}, indent=1))
    assert cmp["agree"] == cmp["entries"], "reference solution and tracer/replay.py disagree"


if __name__ == "__main__":
    main()
