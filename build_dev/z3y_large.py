"""Version 11, new sizes: labels of the large-pool gradients only (fc1/fc2/in_proj weights, tok.weight),
per rank and step, with the copy delay (start - submit) and the order of the copies.

usage: z3y_large.py RUN [GAP_US]
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3x_races import labels  # noqa: E402

LARGE = ("fc1.weight", "fc2.weight", "attn.in_proj_weight", "tok.weight")


def short(p):
    return p.replace("blocks.", "b").replace(".weight", "").replace("attn.in_proj_", "inproj")


def main():
    run = sys.argv[1]
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
    tdir = os.path.join(run, "bug_traced", "trace")
    tot = collections.Counter()
    for rank in range(4):
        recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
        out, copies, detail = labels(recs, gap)
        by_step = collections.defaultdict(list)
        for r in sorted(copies.values(), key=lambda r: r["seq"]):
            if r["op_param"].endswith(LARGE):
                by_step[r.get("step")].append(r)
        print(f"== rank {rank}")
        for s in sorted(by_step):
            row = []
            for r in by_step[s]:
                k = out[(s, r["op_param"])]
                d = (r["t_start_us"] - r["t_submit_us"]) / 1000
                row.append(f"{short(r['op_param'])}:{k[0].upper()}{d:.0f}")
                tot[(d >= 1, k)] += 1
            print(f"  s{s}: " + " ".join(row))
    print(tot)


if __name__ == "__main__":
    main()
