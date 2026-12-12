"""Version 11, small bucket (reduce_bucket_size below the size of fc1/fc2/tok gradients): per rank and step, the
large gradients (fc1/fc2/in_proj weights, tok.weight): copied into the bucket or not, label of the copy, delay,
and the first later write into the copied gradient's memory. Also the validate run against the real numbers.

usage: z3z_large.py RUN
"""
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3x_races import labels, overlaps  # noqa: E402

LARGE = ("fc1.weight", "fc2.weight", "attn.in_proj_weight", "tok.weight")


def large_names():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repro", "z3"))
    from model import TinyLM
    return [n for n, _ in TinyLM().named_parameters() if n.endswith(LARGE)]


def short(p):
    return p.replace("blocks.", "b").replace(".weight", "").replace("attn.in_proj_", "inproj")


def table(recs, names, gap=50.0):
    out, copies, _ = labels(recs, gap)
    ops = [r for r in recs if r["type"] == "op"]
    res = {}
    for c in copies.values():
        if c["op_param"] not in names:
            continue
        first = None
        for o in ops:
            if o["seq"] > c["seq"] and o["stream"] != c["stream"] and \
                    any(overlaps(x, y) for x in c["reads"] for y in o.get("writes", ())):
                first = o
                break
        res[(c["step"], c["op_param"])] = (out[(c["step"], c["op_param"])],
                                           (c["t_start_us"] - c["t_submit_us"]) / 1000, first)
    return res


def main():
    run = sys.argv[1]
    names = large_names()
    tot = collections.Counter()
    for kind in ("bug_traced", "bug_validate"):
        tdir = os.path.join(run, kind, "trace")
        if not os.path.exists(tdir):
            continue
        print(f"##### {kind}")
        for rank in range(4):
            recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
            res = table(recs, names)
            steps = sorted({s for s, _ in res})
            print(f"== rank {rank}: copied large gradients {sorted({short(p) for _, p in res})}")
            for s in steps:
                row = []
                for p in names:
                    if (s, p) not in res:
                        continue
                    k, d, f = res[(s, p)]
                    row.append(f"{short(p)}:{k[0].upper()}{d:.0f}" + ("" if f is None else f"<{f['name'].replace('aten::', '')}"))
                    tot[(kind, d >= 1, k)] += 1
                print(f"  s{s}: " + " ".join(row))
        if kind == "bug_validate" and os.path.exists(os.path.join(run, kind, "validate")):
            conf = collections.Counter()
            for rank in range(4):
                v = torch.load(os.path.join(run, kind, "validate", f"rank{rank}.pt"))
                recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
                res = table(recs, names)
                for step, (loc, buc) in enumerate(zip(v["local"], v["bucket"])):
                    for p in names:
                        real = "correct" if torch.equal(loc[p], buc[p]) else "wrong"
                        lab = res[(step, p)][0] if (step, p) in res else "not_copied"
                        conf[(lab, real)] += 1
                        if (lab, real) in (("correct", "wrong"), ("wrong", "correct"), ("not_copied", "wrong")):
                            print("   MISMATCH", rank, step, p, lab, real)
            print("validate, label vs real (large gradients):", dict(conf))
    print(dict(tot))


if __name__ == "__main__":
    main()
