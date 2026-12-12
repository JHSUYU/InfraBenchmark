"""Second reference solver of task 2: uses only the agent's files (APP_DIR, default /app) and the standard library.

Written unchanged (except the trace path) by a pilot agent (Claude Opus 5.5, pilot 38_2, 2026-12-12) that was given
the hint "check every Python reference, also locals of running functions and loop variables". It replays PyTorch's
caching allocator for the compute stream's large blocks, tracking every allocation that takes a part of a freed
gradient's block. It agrees with the gold on 348 of 351 graded local entries of recording z3v16; build.py grades
only entries that both solvers answer right.

usage: solve_b.py --all OUT.json   verdict of every fc entry ("rank|step|tensor" -> correct / wrong / unknown)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alloc_sim  # noqa: E402

if __name__ == "__main__":
    assert sys.argv[1] == "--all"
    out = {f"{r}|{x['step']}|{x['param']}": x["verdict"] for r in range(4) for x in alloc_sim.run(r)}
    json.dump(out, open(sys.argv[2], "w"))
