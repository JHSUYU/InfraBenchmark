"""Version 11: labels from the trace (z3x_races.labels) against what the bucket really held (validate run).

usage: z3x_validate.py RUN [GAP_US]
"""
import collections
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from z3x_races import labels  # noqa: E402


def main():
    run = sys.argv[1]
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
    vdir = os.path.join(run, "bug_validate")
    total = collections.Counter()
    for rank in range(4):
        v = torch.load(os.path.join(vdir, "validate", f"rank{rank}.pt"))
        recs = json.load(open(os.path.join(vdir, "trace", f"rank{rank}.trace.json")))["records"]
        lab, _, _ = labels(recs, gap)
        conf = collections.Counter()
        bad = []
        for step, (loc, buc) in enumerate(zip(v["local"], v["bucket"])):
            for name, t in loc.items():
                real = "correct" if torch.equal(t, buc[name]) else "wrong"
                k = lab.get((step, name), "no_copy")
                conf[(k, real)] += 1
                if (k, real) in (("correct", "wrong"), ("wrong", "correct")):
                    bad.append((step, name, k, real))
        total.update(conf)
        print(f"rank {rank}: " + ", ".join(f"label {k} / real {r}: {n}" for (k, r), n in sorted(conf.items())))
        for b in bad[:8]:
            print("   MISMATCH", b)
    print("all:", ", ".join(f"label {k} / real {r}: {n}" for (k, r), n in sorted(total.items())))


if __name__ == "__main__":
    main()
