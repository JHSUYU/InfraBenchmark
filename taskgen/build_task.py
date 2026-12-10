"""Build the Harbor task directory from a real recorded run.

usage: build_task.py [--run runs/v2] [--out tasks/deepspeed-silent-divergence]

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
file (tests/gold.json) is computed by tracer/contrib.py from the internal
trace. Neither is written by hand.

Last step of the build: the reference solution, which reads only what the agent
gets, is run for every rank and step and compared with tracer/contrib.py.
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
from contrib import analyse, block_of  # noqa: E402

STATIC = os.path.join(ROOT, "taskgen", "static")
FIRST_STEP = 1  # the trace given to the agent starts here (step 0 is cut off)
MIN_MARGIN_US = 50.0  # a question is only asked if no graded entry is closer than this to flipping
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


def expected_value(x):
    """gold entry for one tensor: block index, "other", or None (not graded)."""
    if x["state"] in ("own", "replaced"):
        return block_of(x["source"])[0]
    if x["state"] == "stale":
        return "other"
    return None


def choose_question(contrib):
    """Fixed rule: among all (rank, step >= FIRST_STEP) whose determinate entries all have a margin of at least
    MIN_MARGIN_US, take the one with (1) most different kinds of answers, (2) most different replacement
    distances, (3) most determinate entries; ties go to the lowest rank, then the lowest step."""
    best = None
    for rank, steps in contrib.items():
        for step, info in steps.items():
            if step < FIRST_STEP:
                continue
            det = {n: x for n, x in info.items() if x["state"] != "indeterminate"}
            if not det or min(x["margin_us"] for x in det.values()) < MIN_MARGIN_US:
                continue
            dist = {block_of(n)[0] - block_of(x["source"])[0] for n, x in det.items() if x["state"] == "replaced"}
            kinds = len(dist) + ("own" in {x["state"] for x in det.values()}) + ("stale" in
                                                                                {x["state"] for x in det.values()})
            key = (kinds, len(dist), len(det), -rank, -step)
            if best is None or key > best[0]:
                best = (key, rank, step)
    assert best is not None, "no (rank, step) qualifies"
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "v2"))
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

    # ---- traces (cut off before FIRST_STEP, internal fields removed) + what each rank contributed
    contrib, stats, last_step = {}, {}, None
    rank = 0
    while True:
        path = os.path.join(args.run, "buggy_traced", "trace", f"rank{rank}.trace.json")
        if not os.path.exists(path):
            break
        t = json.load(open(path))
        records = t["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        contrib[rank] = analyse(records, t["buf_names"])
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
    q_rank, q_step = choose_question(contrib)
    info = contrib[q_rank][q_step]
    n_blocks = 1 + max(block_of(n)[0] for n in info)
    names = [f"blocks.{b}.{kind}" for b in range(n_blocks) for kind in ("weight", "bias")]
    assert sorted(names) == sorted(info), "unexpected parameter names"
    gold = {
        "rank": q_rank,
        "step": q_step,
        "n_blocks": n_blocks,
        "expected": {n: expected_value(info[n]) for n in names},
        "produced_by": "taskgen/build_task.py from tracer/contrib.py; question chosen by choose_question()",
        "min_margin_us_of_graded_entries": min(x["margin_us"] for x in info.values() if x["state"] != "indeterminate"),
    }
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"), indent=1)

    # ---- static files (some with the question filled in)
    for rel in ("task.toml", "environment/Dockerfile", "solution/solve.py", "tests/test.sh", "tests/grade.py"):
        shutil.copy2(os.path.join(STATIC, rel), os.path.join(out, rel))
    fill = {"@RANK@": q_rank, "@STEP@": q_step, "@FIRST@": FIRST_STEP, "@LAST@": last_step,
            "@NTENSORS@": 2 * n_blocks, "@LASTBLOCK@": n_blocks - 1}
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

    # ---- cross-check: the reference solution (agent-visible files only) against tracer/contrib.py,
    #      for every rank and every step that is in the trace given to the agent
    dump = os.path.join(out, "tests", ".solver_dump.json")
    subprocess.run([sys.executable, os.path.join(out, "solution", "solve.py"), "--dump-all", dump], check=True,
                   env=dict(os.environ, APP_DIR=data))
    solver = json.load(open(dump))
    os.remove(dump)
    cmp = {"entries": 0, "agree": 0, "determinate_in_gold": 0, "disagreements": []}
    for r in range(n_ranks):
        for step, table in contrib[r].items():
            if step < FIRST_STEP:
                continue
            for name, x in table.items():
                want = expected_value(x)
                got = solver[str(r)][str(step)][name]
                same = (got == "unknown") if want is None else (got == want)
                cmp["entries"] += 1
                cmp["agree"] += same
                cmp["determinate_in_gold"] += want is not None
                if not same:
                    cmp["disagreements"].append([r, step, name, want, got])
    cmp["disagreements"] = cmp["disagreements"][:20]

    counts = {}
    for v in gold["expected"].values():
        k = "not graded" if v is None else "other" if v == "other" else "block index"
        counts[k] = counts.get(k, 0) + 1
    print(json.dumps({"task_dir": os.path.relpath(out, ROOT), "ranks": n_ranks, "library_py_files": n_py,
                      "per_rank": stats, "question": {"rank": q_rank, "step": q_step}, "gold_entries": counts,
                      "min_margin_us_of_graded_entries": gold["min_margin_us_of_graded_entries"],
                      "reference_solution_vs_contrib": cmp}, indent=1))
    assert cmp["agree"] == cmp["entries"], "reference solution and tracer/contrib.py disagree"


if __name__ == "__main__":
    main()
