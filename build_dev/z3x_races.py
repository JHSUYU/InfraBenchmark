"""Version 11 probe: for every copy of a parameter's gradient into the bucket buffer (reduce stream), did an
unordered write land in the gradient's memory before the copy read it? (internal trace: real memory regions)

usage: z3x_races.py RUN [GAP_US]
label per (rank, step, parameter): wrong (an unordered write ended >= GAP before the copy started), undecided
(some unordered write within GAP of the copy), correct (every unordered write started >= GAP after it ended).
Also: the "blocked" heuristic (the copy started >= 1 ms after it was submitted) against the label.
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tracer"))
from check import find_pairs  # noqa: E402


def overlaps(x, y):
    return x[0] == y[0] and x[1] < y[1] + y[2] and y[1] < x[1] + x[2]


def labels(recs, gap):
    pairs = find_pairs(recs)
    copies = {r["seq"]: r for r in recs if r["type"] == "op" and r["name"] == "aten::copy_" and r.get("op_param")}
    out = {}
    detail = collections.defaultdict(list)
    for r in copies.values():
        out[(r.get("step"), r["op_param"])] = "correct"
    for a, b, _ in pairs:
        for rd, wr in ((a, b), (b, a)):
            if rd["seq"] not in copies:
                continue
            src = rd["reads"]
            if not any(overlaps(x, y) for x in src for y in wr.get("writes", ())):
                continue
            key = (rd.get("step"), rd["op_param"])
            if wr["t_end_us"] + gap <= rd["t_start_us"]:
                k = "wrong"
            elif wr["t_start_us"] >= rd["t_end_us"] + gap:
                k = "correct"
            else:
                k = "undecided"
            detail[key].append((k, wr["seq"], wr["name"], wr["stream"], round(rd["t_start_us"] - wr["t_end_us"])))
            if k == "wrong" or (k == "undecided" and out[key] == "correct"):
                out[key] = k
    return out, copies, detail


def main():
    run = sys.argv[1]
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
    tdir = os.path.join(run, "bug_traced", "trace")
    allc = collections.Counter()
    for rank in range(4):
        recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
        out, copies, detail = labels(recs, gap)
        heur = collections.Counter()
        for r in copies.values():
            blocked = r["t_start_us"] - r["t_submit_us"] >= 1000
            heur[(blocked, out[(r.get("step"), r["op_param"])])] += 1
        per_step = collections.defaultdict(collections.Counter)
        for (s, p), k in out.items():
            per_step[s][k] += 1
            allc[k] += 1
        print(f"== rank {rank}: copies {len(copies)}; blocked/label: " +
              ", ".join(f"{'blocked' if b else 'free'}->{k} {n}" for (b, k), n in sorted(heur.items(), key=str)))
        for s in sorted(per_step, key=lambda x: -1 if x is None else x):
            wrong = sorted(p for (ss, p), k in out.items() if ss == s and k == "wrong")
            print(f"   step {s}: {dict(per_step[s])}  wrong: {' '.join(wrong)[:300]}")
        if rank == 0:
            for key in sorted(detail, key=str)[:12]:
                print("     ", key, detail[key][:3])
    print("all:", dict(allc))


if __name__ == "__main__":
    main()
