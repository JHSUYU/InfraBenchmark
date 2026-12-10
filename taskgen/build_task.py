"""Build the Harbor task directory from a real recorded run.

usage: build_task.py [--run runs/final] [--out tasks/deepspeed-silent-divergence]

Inputs (all produced by real GPU runs, see repro/ and tracer/):
    RUN/off_traced/train.log                 reference log
    RUN/buggy_traced/train.log               suspect log
    RUN/buggy_traced/trace/rankN.trace.json  internal trace (tracer/join.py)
    the deepspeed package installed in .venv (0.14.2)

What the agent gets is derived mechanically:
    trace/rankN.jsonl   internal trace with ONLY these fields kept:
                        seq, type, name, stream, event, step (markers only),
                        t_us, t_submit_us, t_start_us, t_end_us, kernels
                        -> no buffer ids, no memory ranges, no code locations
    src/deepspeed/      the .py files of the installed package, minus the file
                        that states the version
    src/train.py        repro/train.py with the recorder blocks cut out
The gold file (tests/gold.json) is computed by tracer/check.py from the
internal trace. It is never written by hand.
"""
import argparse
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from check import describe, find_pairs  # noqa: E402

STATIC = os.path.join(ROOT, "taskgen", "static")
KEEP = {
    "op": ("seq", "type", "name", "stream", "t_submit_us", "t_start_us", "t_end_us", "kernels"),
    "event_record": ("seq", "type", "event", "stream", "t_us"),
    "event_wait": ("seq", "type", "event", "stream", "t_us"),
    "sync_stream": ("seq", "type", "stream", "t_us"),
    "sync_device": ("seq", "type", "t_us"),
    "sync_event": ("seq", "type", "event", "t_us"),
    "step_begin": ("seq", "type", "step", "t_us"),
}
# Strings that must not appear anywhere in what the agent sees.
FORBIDDEN = [
    os.environ.get("USER", "\0"), "/u/", "/home/", "site-packages", "affogato", "lynx", "cheetah", "jaguar",
    "0.14.2", "0.14.3", "5545", "5606"
]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "final"))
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

    # ---- static files
    for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh", "solution/solve.py",
                "tests/test.sh", "tests/grade.py"):
        shutil.copy2(os.path.join(STATIC, rel), os.path.join(out, rel))
    shutil.copy2(os.path.join(STATIC, "trace_docs", "README.md"), os.path.join(data, "trace", "README.md"))

    # ---- logs (rank 0 logs of the two real runs, unmodified)
    shutil.copy2(os.path.join(args.run, "off_traced", "train.log"), os.path.join(data, "logs", "reference.log"))
    shutil.copy2(os.path.join(args.run, "buggy_traced", "train.log"), os.path.join(data, "logs", "suspect.log"))

    # ---- traces + gold
    gold = {"ranks": {}}
    stats = {}
    rank = 0
    while True:
        path = os.path.join(args.run, "buggy_traced", "trace", f"rank{rank}.trace.json")
        if not os.path.exists(path):
            break
        records = json.load(open(path))["records"]
        assert [r["seq"] for r in records] == list(range(len(records)))
        with open(os.path.join(data, "trace", f"rank{rank}.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps({k: r[k] for k in KEEP[r["type"]]}) + "\n")
        pairs = describe(find_pairs(records))
        man = sorted([min(p["first"], p["second"]), max(p["first"], p["second"])] for p in pairs if p["manifested"])
        rest = sorted([min(p["first"], p["second"]), max(p["first"], p["second"])] for p in pairs
                      if not p["manifested"])
        gold["ranks"][str(rank)] = {"manifested": man, "unordered_not_manifested": rest}
        stats[rank] = {"records": len(records), "manifested": len(man), "unordered_not_manifested": len(rest)}
        rank += 1
    assert rank > 0, "no traces found"
    json.dump(gold, open(os.path.join(out, "tests", "gold.json"), "w"))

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
    for r in range(rank):
        for line in open(os.path.join(data, "trace", f"rank{r}.jsonl")):
            assert not ({"reads", "writes", "where", "inexact_ranges"} & set(json.loads(line))), "internal field leaked"
    assert not leaks, f"forbidden strings in agent-visible files: {leaks[:10]}"
    instr = open(os.path.join(out, "instruction.md")).read().lower()
    for pattern in (r"\brac(e|es|y|ing)\b", r"synchroni", r"wait_stream", r"ipg_", r"\bunordered\b"):
        assert not re.search(pattern, instr), f"instruction matches {pattern!r}"

    print(json.dumps({"task_dir": os.path.relpath(out, ROOT), "ranks": rank, "library_py_files": n_py, "per_rank": stats},
                     indent=1))


if __name__ == "__main__":
    main()
