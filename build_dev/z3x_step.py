"""Version 11: one rank, one step: every gradient copy with its delay, label and the first later write into the
gradient's memory (internal trace). usage: z3x_step.py TRACE_DIR RANK STEP"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from z3x_races import labels, overlaps
tdir, rank, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
lab, copies, _ = labels(recs, 50.0)
ops = [r for r in recs if r["type"] == "op"]
for c in sorted((c for c in copies.values() if c.get("step") == step), key=lambda r: r["seq"]):
    rd = c["reads"]
    first = None
    for o in ops:
        if o["seq"] <= c["seq"] or o["stream"] == c["stream"]:
            continue
        if any(overlaps(x, y) for x in rd for y in o.get("writes", ())):
            first = o
            break
    n = sum(x[2] for x in rd) // 4
    d = (c["t_start_us"] - c["t_submit_us"]) / 1000
    f = "-" if first is None else f"{first['name']} s{first['stream']} seq{first['seq']} dt={(first['t_end_us'] - c['t_start_us']) / 1000:.1f}ms"
    print(f"{c['seq']:6d} {c['op_param']:28s} n={n:7d} delay={d:7.1f}ms {lab[(step, c['op_param'])]:8s} first-write: {f}")
