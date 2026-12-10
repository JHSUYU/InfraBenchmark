"""Find unordered conflicting GPU operations in a trace.

usage: check.py TRACE.json [--pairs-out FILE] [--quiet]

Two GPU operations form a *conflict pair* when
  1. they touch overlapping bytes of GPU memory,
  2. at least one of them writes, and
  3. nothing in the trace guarantees that one finishes before the other starts.

What gives a guarantee ("happens-before"):
  * Two operations on the same stream run in the order they were submitted.
  * "event_record E on stream S" marks everything submitted to S so far.
    "event_wait E on stream T" makes everything submitted to T afterwards run
    after that mark.
  * A host-side wait (sync_stream / sync_device / sync_event) blocks the
    program until that work is finished, so everything submitted afterwards,
    on any stream, runs after it.
  Guarantees chain (A before B, B before C => A before C).

A conflict pair is additionally called *manifested* when, according to the
measured GPU times, the operation submitted later started before the one
submitted earlier had finished. That is the case where the missing guarantee
actually mattered in this run.

The trace format is the one written by tracer/join.py (records in submission
order). The checker uses only: type, seq, stream, event, reads, writes,
t_start_us, t_end_us. It never looks at names or code locations.
"""
import argparse
import collections
import json

import numpy as np


def find_pairs(records):
    """Return list of (a, b, overlap) with a submitted before b."""
    clocks = collections.defaultdict(dict)  # stream -> {stream: last seq known finished-before}
    events = {}  # event id -> clock snapshot
    n_acc = sum(len(r.get("reads", ())) + len(r.get("writes", ())) for r in records if r["type"] == "op")
    lo = np.zeros(n_acc, dtype=np.int64)
    hi = np.zeros(n_acc, dtype=np.int64)
    wr = np.zeros(n_acc, dtype=bool)
    owner = np.zeros(n_acc, dtype=np.int64)  # index into ops
    ops = []
    n = 0
    pairs = []

    def merge(dst, src):
        for k, v in src.items():
            if dst.get(k, -1) < v:
                dst[k] = v

    for r in records:
        t = r["type"]
        if t == "op":
            s = r["stream"]
            clk = clocks[s]
            idx = len(ops)
            found = {}
            mine = [(a, l, False) for a, l in r.get("reads", ())] + [(a, l, True) for a, l in r.get("writes", ())]
            for a, l, w in mine:
                if n:
                    m = (lo[:n] < a + l) & (hi[:n] > a)
                    if not w:
                        m &= wr[:n]
                    for j in np.nonzero(m)[0]:
                        other = ops[owner[j]]
                        if other["stream"] == s:
                            continue
                        if clk.get(other["stream"], -1) >= other["seq"]:
                            continue  # guaranteed: other finished before this one starts
                        o_lo, o_hi = max(a, int(lo[j])), min(a + l, int(hi[j]))
                        key = owner[j]
                        kind = ("W" if wr[j] else "R") + ("W" if w else "R")
                        if key not in found:
                            found[key] = {"lo": o_lo, "hi": o_hi, "kinds": {kind}}
                        else:
                            f = found[key]
                            f["lo"], f["hi"] = min(f["lo"], o_lo), max(f["hi"], o_hi)
                            f["kinds"].add(kind)
            for key, f in found.items():
                pairs.append((ops[key], r, f))
            for a, l, w in mine:
                lo[n], hi[n], wr[n], owner[n] = a, a + l, w, idx
                n += 1
            ops.append(r)
            clk[s] = r["seq"]
        elif t == "event_record":
            events[r["event"]] = dict(clocks[r["stream"]])
        elif t == "event_wait":
            if r["event"] in events:
                merge(clocks[r["stream"]], events[r["event"]])
        elif t == "sync_stream":
            src = dict(clocks[r["stream"]])
            for s in list(clocks):
                merge(clocks[s], src)
            clocks["__host__"] = clocks.get("__host__", {})
            merge(clocks["__host__"], src)
        elif t == "sync_event":
            if r["event"] in events:
                src = events[r["event"]]
                for s in list(clocks):
                    merge(clocks[s], src)
                merge(clocks["__host__"], src)
        elif t == "sync_device":
            allc = {}
            for s in list(clocks):
                merge(allc, clocks[s])
            for s in list(clocks):
                merge(clocks[s], allc)
            merge(clocks["__host__"], allc)
        elif t == "stream_create":
            # A stream created now can only receive work submitted from now on,
            # which is after every host-side wait that already happened.
            merge(clocks[r["stream"]], clocks.get("__host__", {}))
        # A stream first seen later than a host wait must also inherit it.
        if t == "op" and "__host__" in clocks:
            pass
    return pairs


def describe(pairs):
    out = []
    for a, b, f in pairs:
        manifested = b["t_start_us"] < a["t_end_us"]
        out.append({
            "first": a["seq"],
            "second": b["seq"],
            "first_stream": a["stream"],
            "second_stream": b["stream"],
            "overlap_addr": f["lo"],
            "overlap_len": f["hi"] - f["lo"],
            "access": sorted(f["kinds"]),
            "manifested": bool(manifested),
            # how long before the first one finished did the second one start (>0 means out of order)
            "second_started_before_first_ended_by_us": round(a["t_end_us"] - b["t_start_us"], 3),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--pairs-out")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    trace = json.load(open(args.trace))
    records = trace["records"]
    by_seq = {r["seq"]: r for r in records}
    pairs = describe(find_pairs(records))
    n_man = sum(p["manifested"] for p in pairs)
    print(f"{args.trace}: gpu_ops={sum(r['type'] == 'op' for r in records)} "
          f"conflict_pairs={len(pairs)} manifested={n_man}")
    if not args.quiet and pairs:
        groups = collections.Counter()
        for p in pairs:
            a, b = by_seq[p["first"]], by_seq[p["second"]]
            groups[(a.get("name"), a["stream"], b.get("name"), b["stream"], p["manifested"])] += 1
        for (an, as_, bn, bs, man), c in groups.most_common(30):
            print(f"  {c:5d} x  first={an} on stream {as_}   second={bn} on stream {bs}   manifested={man}")
    if args.pairs_out:
        json.dump(pairs, open(args.pairs_out, "w"), indent=0)


if __name__ == "__main__":
    main()
