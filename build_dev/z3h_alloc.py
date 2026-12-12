"""Version 11 (z3h): the compute stream's large blocks (> 1 MiB) in the validate run's allocator log, one step of
one rank: action, size, address relative to the lowest large address seen. usage: z3h_alloc.py RUN RANK FIRST LAST"""
import collections, os, pickle, sys
MB = 1 << 20
run, rank, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
ev = [e for t in tr if t for e in t]
big = [e for e in ev if e["size"] > MB and e["stream"] == 0]
base = min(e["addr"] for e in big)
print("stream-0 large events", len(big), collections.Counter((e["action"], e["size"]) for e in big).most_common(8))
for i, e in enumerate(big[a:b], a):
    print(f"{i:5d} {e['action']:15s} {e['size'] / MB:7.3f}MB @{(e['addr'] - base) / MB:8.3f}  t={e['time_us']}")
