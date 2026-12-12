"""Version 12 study: per rank, how the answers of the wrong beliefs and of other starting layouts compare with the
gold labels (tracer/pool_z3.py; gold: tracer/grad_copy_z3.py).  usage: z3k_naive.py RUN [RANK ...]"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from grad_copy_z3 import gradient_reads, large_names  # noqa: E402
from pool_z3 import belief_labels  # noqa: E402


def analyse(run, rank, gaps=(0.0,), verbose=False):
    tdir = os.path.join(run, "bug_traced", "trace")
    recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
    names = sorted({r["op_param"] for r in recs if r.get("op_param")})
    sizes = {n: (286720 if n.endswith(("fc1.weight", "fc2.weight")) else 307200 if n.endswith("in_proj_weight")
                 else 327680) for n in large_names(names)}
    gold = gradient_reads(recs, names, sizes)
    lab, nd, nw = belief_labels(tdir, rank, recs, gaps, verbose)
    out = {}
    for k in lab["real"]:
        out[k] = {"gold": gold[k]["labels"][gaps[0]], **{kind: lab[kind][k][gaps[0]] for kind in lab}}
    return out, nd, nw


def main():
    run = sys.argv[1]
    for rank in [int(x) for x in sys.argv[2:]] or [0, 1, 2, 3]:
        out, nd, nw = analyse(run, rank, verbose=True)
        for kind in sorted(next(iter(out.values()))):
            bad = sum(v[kind] != v["gold"] for v in out.values())
            print(f"  {kind:16s} differs from gold on {bad} of {len(out)}")


if __name__ == "__main__":
    main()
