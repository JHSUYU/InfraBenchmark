import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/work')
from replay import build_ops, MODIFY
from model import numel
ops, buckets = build_ops(0, 2)
L = "ABCDEFGHIJKLM"
# for every pair (cross-stream) of ops on the same buffer with overlapping regions, print time gap
bufops = [o for o in ops if o["mem"].startswith("buf")]
rows = []
for i, x in enumerate(bufops):
    for y in bufops[i+1:]:
        if x["mem"] != y["mem"] or x["stream"] == y["stream"] or x["bucket"] == y["bucket"]: continue
        if not (x["hi"] > y["lo"] and x["lo"] < y["hi"]): continue
        if x["kind"] not in MODIFY and y["kind"] not in MODIFY: continue
        a, b = (x, y) if x["st"] <= y["st"] else (y, x)
        gap = b["st"] - a["en"]
        rows.append((gap, a, b))
rows.sort(key=lambda t: t[0])
for gap, a, b in rows[:15]:
    print(f"gap={gap:9.1f}us  {a['mem']} {L[a['bucket']]}:{a['kind']}(seq {a['seq']}, s{a['stream']}, {a['st']}-{a['en']}, [{a['lo']},{a['hi']}))"
          f" -> {L[b['bucket']]}:{b['kind']}(seq {b['seq']}, s{b['stream']}, {b['st']}-{b['en']}, [{b['lo']},{b['hi']}))")
print("min gap", rows[0][0], "pairs", len(rows))
