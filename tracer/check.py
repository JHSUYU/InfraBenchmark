"""Find unordered conflicting GPU operations in a trace.

usage: check.py TRACE.json [--pairs-out FILE] [--quiet]

Two GPU operations form a *conflict pair* when
  1. they touch overlapping bytes of GPU memory (memory is identified by the
     region numbers and relative offsets the recorder assigned, not by address;
     two buffers that occupied the same memory at different times count as the
     same memory),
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
    bf = np.zeros(n_acc, dtype=np.int64)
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
        if t in ("op", "event_wait", "event_record") and r["stream"] not in clocks:
            # First time this stream is used: whatever the host already waited for is finished.
            clocks[r["stream"]] = dict(clocks.get("__host__", {}))
        if t == "op":
            s = r["stream"]
            clk = clocks[s]
            idx = len(ops)
            found = {}
            mine = [(b, a, l, False) for b, a, l in r.get("reads", ())] + \
                   [(b, a, l, True) for b, a, l in r.get("writes", ())]
            for b, a, l, w in mine:
                if n:
                    m = (bf[:n] == b) & (lo[:n] < a + l) & (hi[:n] > a)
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
                            found[key] = {"buf": b, "lo": o_lo, "hi": o_hi, "kinds": {kind}}
                        else:
                            f = found[key]
                            f["lo"], f["hi"] = min(f["lo"], o_lo), max(f["hi"], o_hi)
                            f["kinds"].add(kind)
            for key, f in found.items():
                pairs.append((ops[key], r, f))
            for b, a, l, w in mine:
                bf[n], lo[n], hi[n], wr[n], owner[n] = b, a, a + l, w, idx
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
            clocks.setdefault("__host__", {})
            for s in list(clocks):
                merge(clocks[s], src)
        elif t == "sync_event":
            if r["event"] in events:
                src = events[r["event"]]
                clocks.setdefault("__host__", {})
                for s in list(clocks):
                    merge(clocks[s], src)
        elif t == "sync_device":
            clocks.setdefault("__host__", {})
            allc = {}
            for s in list(clocks):
                merge(allc, clocks[s])
            for s in list(clocks):
                merge(clocks[s], allc)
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
            "buffer": f["buf"],
            "overlap_offset": f["lo"],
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
        names = dict(trace.get("buf_names", {}))  # old traces: buffer serial -> name
        for rid, _, name in trace.get("named_ranges", []):  # region -> names of DeepSpeed buffers in it
            names[str(rid)] = (names[str(rid)] + "|" + name) if str(rid) in names else name

        def site(r):
            w = [x for x in r.get("where", []) if "/deepspeed/" in x]
            return w[0].split("/deepspeed/")[-1] if w else "(no python frame)"

        groups = collections.Counter()
        for p in pairs:
            a, b = by_seq[p["first"]], by_seq[p["second"]]
            groups[(a.get("name"), a["stream"], site(a), b.get("name"), b["stream"], site(b),
                    names.get(str(p["buffer"]), "buf"), p["manifested"])] += 1
        for (an, as_, aw, bn, bs, bw, buf, man), c in sorted(groups.items(), key=lambda x: -x[1])[:40]:
            print(f"  {c:5d} x  {buf}: first={an} stream {as_} [{aw}]  second={bn} stream {bs} [{bw}]  manifested={man}")
    if args.pairs_out:
        json.dump(pairs, open(args.pairs_out, "w"), indent=0)


if __name__ == "__main__":
    main()
