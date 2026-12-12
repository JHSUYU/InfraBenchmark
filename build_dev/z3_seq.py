"""Print the compute stream's large-pool allocator events (validate run) of one step for one rank, with the
Python frame that caused each allocation. usage: z3_seq.py RUN RANK [first_event] [count]"""
import os, pickle, sys
MB = 1 << 20
run, rank = sys.argv[1], int(sys.argv[2])
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
count = int(sys.argv[4]) if len(sys.argv) > 4 else 120
tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
ev = [e for t in tr if t for e in t if e["stream"] == 0 and e["size"] > MB]
print(len(ev), "events; keys", sorted(ev[0].keys()))
segs = [(e["addr"], e["size"]) for e in ev if e["action"] == "segment_alloc"]
def where(a):
    for i, (s, n) in enumerate(segs):
        if s <= a < s + n:
            return f"seg{i}+{(a - s) / MB:6.3f}"
    return "old"
for i, e in enumerate(ev[first:first + count], first):
    fr = e.get("frames") or []
    py = [f for f in fr if f["filename"].endswith(".py")]
    loc = " < ".join(f"{os.path.basename(f['filename'])}:{f['line']}:{f['name']}" for f in py[:3])
    print(f"{i:5d} {e['action']:15s} {e['size'] / MB:6.3f} {where(e['addr']):14s} {loc}")
