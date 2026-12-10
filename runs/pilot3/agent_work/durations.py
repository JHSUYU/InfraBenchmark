import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/work')
from replay import build_ops
from model import numel
from collections import defaultdict
d = defaultdict(list)
for r in range(4):
    for s in range(1, 8):
        ops, _ = build_ops(r, s)
        for o in ops:
            if o["kind"] == "W" and o["seq"] >= 0:
                d[o["param"]].append(o["en"] - o["st"])
for p in sorted(d, key=lambda p: numel[p]):
    v = d[p]
    print(f"{p:22s} n={numel[p]:6d} mean={sum(v)/len(v):.2f} min={min(v):.1f} max={max(v):.1f}")
