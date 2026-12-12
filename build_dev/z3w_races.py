"""Version 10 probe: where do writes on another stream land in memory that a compute kernel reads, before that
kernel ran? (internal trace: real memory regions)

usage: z3w_races.py RUN [GAP_US]
For each rank and step: the unordered (read, write) pairs on overlapping memory, split by GPU time into
"write before the read" (the read got other data), "write after" and "too close to tell".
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


def main():
    run = sys.argv[1]
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
    tdir = os.path.join(run, "bug_traced", "trace")
    for r in range(4):
        recs = json.load(open(os.path.join(tdir, f"rank{r}.trace.json")))["records"]
        by_seq = {x["seq"]: x for x in recs}
        pairs = find_pairs(recs)
        kinds = collections.Counter()
        hits = collections.defaultdict(list)
        for a, b, _ in pairs:
            # a submitted before b; the hazard: b writes memory a reads (or writes), and b ran before a finished
            for rd, wr in ((a, b), (b, a)):
                if not any(overlaps(x, y) for x in rd.get("reads", ()) for y in wr.get("writes", ())):
                    continue
                if rd is a:  # the write was submitted later
                    if wr["t_start_us"] >= rd["t_end_us"] + gap:
                        k = "write_after_read"
                    elif wr["t_end_us"] + gap <= rd["t_start_us"]:
                        k = "write_before_read"
                    else:
                        k = "close"
                else:  # the read was submitted later than the write: the usual order, unless it ran first
                    if rd["t_end_us"] + gap <= wr["t_start_us"]:
                        k = "read_ran_first"
                    elif wr["t_end_us"] + gap <= rd["t_start_us"]:
                        k = "write_first_as_submitted"
                    else:
                        k = "close"
                kinds[(rd.get("step"), k)] += 1
                if k in ("write_before_read", "close", "read_ran_first"):
                    hits[rd.get("step")].append((k, rd["seq"], rd["name"], rd.get("stream"), wr["seq"], wr["name"],
                                                 wr.get("stream"), wr.get("op_param")))
        print(f"== rank {r}: unordered pairs {len(pairs)}")
        steps = sorted({s for s, _ in kinds}, key=lambda s: -1 if s is None else s)
        for s in steps:
            print(f"   step {s}: " + ", ".join(f"{k} {n}" for (ss, k), n in sorted(kinds.items(), key=str) if ss == s))
            for h in hits.get(s, [])[:6]:
                print("      ", h)


if __name__ == "__main__":
    main()
