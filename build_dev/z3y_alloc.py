"""Version 11: the caching allocator's own log (validate run, torch.cuda.memory history) - large blocks only.

usage: z3y_alloc.py RUN RANK [FIRST_N]
Prints the large-pool (> 1 MiB) events of each stream in order: action, segment, offset in it, size.
"""
import collections
import os
import pickle
import sys

MB = 1 << 20


def load(run, rank):
    tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
    dev = [t for t in tr if t]
    assert len(dev) == 1, [len(t) for t in tr]
    return dev[0]


def main():
    run, rank = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    ev = load(run, rank)
    print("entries", len(ev), "keys", sorted(ev[0].keys()))
    print("actions", collections.Counter(e["action"] for e in ev))
    print("streams", collections.Counter(e["stream"] for e in ev).most_common())
    segs = {}  # segment base -> size
    big = [e for e in ev if e["size"] > MB]
    print("large events", len(big), collections.Counter((e["action"], e["size"]) for e in big).most_common(20))
    for e in big[:n]:
        if e["action"] == "segment_alloc":
            segs[e["addr"]] = e["size"]
        base = max((b for b in segs if b <= e["addr"] < b + segs[b]), default=None)
        where = f"seg{list(segs).index(base)}+{(e['addr'] - base) / MB:7.3f}" if base is not None else "seg?"
        print(f"{e['action']:15s} s={e['stream'] % 100000:6d} {where:16s} {e['size'] / MB:7.3f}MB")


if __name__ == "__main__":
    main()
