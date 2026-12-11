"""Fairness study for task 2 v4 (internal records only): every look into the kept-buffer pool (pool_take, logged by
repro/z3/train.py in the traced run) with the real answer of each event.query(). For each answer: margin = moment of
the look - moment the GPU reached the event (from the op timeline of the trace). An agent sees the op timeline and
the host submit time of the gather that follows the look, so it can tell the answer when the margin is clearly
positive (done) or negative (not done).
usage: z3i_pool_margins.py TRACE_DIR [GAP_US]"""
import collections, json, os, sys
d = sys.argv[1]
gap = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
out = {}
for rank in range(4):
    recs = json.load(open(f"{d}/rank{rank}.trace.json"))["records"]
    front, done_at = collections.defaultdict(float), {}
    close, wrong_side, n, n_steps = [], [], 0, collections.Counter()
    nxt_submit, prev_host = {}, {}
    pending, last_host = [], 0.0
    VISIBLE = ("op", "event_record", "event_wait", "sync_event", "sync_stream", "sync_device")
    for r in recs:
        if r["type"] in VISIBLE:
            host = r["t_submit_us"] if r["type"] == "op" else r["t_us"]
            for p in pending:
                nxt_submit[p] = host
            pending, last_host = [], host
        if r["type"] == "op":
            front[r["stream"]] = max(front[r["stream"]], r["t_end_us"])
        elif r["type"] == "event_wait" and r.get("event") in done_at:
            front[r["stream"]] = max(front[r["stream"]], done_at[r["event"]])
        elif r["type"] == "event_record":
            done_at[r["event"]] = front[r["stream"]]
        elif r["type"] == "pool_take":
            pending.append(r["seq"])
            prev_host[r["seq"]] = last_host
    for r in recs:
        if r["type"] != "pool_take":
            continue
        t_look = r["t_us"]
        # what an agent sees: the host times of the visible records just before and just after the look
        t_lo, t_hi = prev_host.get(r["seq"], t_look), nxt_submit.get(r["seq"], t_look)
        for x in r["looked"]:
            n += 1
            c = done_at.get(x["event"])
            if c is None:
                wrong_side.append((r["step"], "event not in trace", x))
                continue
            m_real = t_look - c
            if (m_real > 0) != x["done"]:
                wrong_side.append((r["step"], round(m_real), x["done"]))
            clear = (c + gap <= t_lo and x["done"]) or (c - gap >= t_hi and not x["done"])
            if not clear:
                close.append((r["step"], r["seq"], round(m_real), round(t_lo - c), round(t_hi - c), x["done"],
                              r["numel"], x["numel"]))
                n_steps[r["step"]] += 1
    out[rank] = close
    print(f"rank {rank}: answers {n}, real answer on the other side of the timeline {len(wrong_side)}, "
          f"not clear from the visible records (gap {gap:.0f} us) {len(close)} per step {dict(n_steps)}")
    for w in wrong_side[:4]:
        print("   other side:", w)
    for c in close[:8]:
        print("   close:", c)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(d)), "pool_margins.json"), "w"))
