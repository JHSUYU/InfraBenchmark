"""Parse the per-rank traces into steps, bucket copies and flush groups."""
import json
import os

TRACE = "/tmp/claude-15537507/s/242905464494/scratchpad/pilot4/app/trace"


def load(rank):
    with open(os.path.join(TRACE, f"rank{rank}.jsonl")) as f:
        return [json.loads(l) for l in f]


def split_steps(recs):
    """Return dict step -> list of records. Step boundaries at forward start (aten::embedding on stream 7).
    The segment before the first embedding is the tail of step (first_full - 1)."""
    idx = [i for i, d in enumerate(recs) if d["type"] == "op" and d["name"] == "aten::embedding"]
    n_full = len(idx)
    last_step = 7
    first_full = last_step - n_full + 1
    steps = {first_full - 1: recs[:idx[0]]}
    for k, i in enumerate(idx):
        j = idx[k + 1] if k + 1 < len(idx) else len(recs)
        steps[first_full + k] = recs[i:j]
    return steps


def backward_structure(seg):
    """From a full step segment: list of items in order:
    ('copy', rec) for stream-7 copy_ ops during backward,
    ('flush', dict) for flush groups, until the sync_device that ends backward."""
    items = []
    i = 0
    n = len(seg)
    # backward ends at first sync_device
    end = next(k for k, d in enumerate(seg) if d["type"] == "sync_device")
    while i < end:
        d = seg[i]
        if d["type"] == "op" and d["stream"] == 7 and d["name"] == "aten::copy_":
            items.append(("copy", d))
            i += 1
            continue
        if d["type"] == "event_record" and d["stream"] == 7 and i + 1 < n and seg[i + 1]["type"] == "event_wait" \
                and seg[i + 1]["stream"] == 20 and seg[i + 1]["event"] == d["event"]:
            fl = dict(ev_rec=d, ev_wait=seg[i + 1], ops20=[], ar=None, pre=[], post=[])
            i += 2
            # collect comm-side records until next stream-7 op/event or sync_device
            while i < end:
                e = seg[i]
                if e["type"] == "op" and e["stream"] == 7:
                    break
                if e["type"] == "event_record" and e["stream"] == 7:
                    break
                if e["type"] == "op" and e["stream"] == 20:
                    fl["ops20"].append(e)
                    (fl["post"] if fl["ar"] is not None else fl["pre"]).append(e)
                elif e["type"] == "op" and e["stream"] == 16:
                    assert fl["ar"] is None
                    fl["ar"] = e
                elif e["type"] in ("event_record", "event_wait"):
                    fl.setdefault("events", []).append(e)
                else:
                    raise RuntimeError(f"unexpected {e}")
                i += 1
            items.append(("flush", fl))
            continue
        i += 1
    return items, end


if __name__ == "__main__":
    for r in range(4):
        recs = load(r)
        steps = split_steps(recs)
        print("rank", r, "steps", sorted(steps), "first-seg len", len(steps[min(steps)]))
        for s in sorted(steps)[1:]:
            items, end = backward_structure(steps[s])
            ncopy = sum(1 for t, _ in items if t == "copy")
            nfl = sum(1 for t, _ in items if t == "flush")
            # pattern: copies per flush gap
            pat = []
            c = 0
            for t, x in items:
                if t == "copy":
                    c += 1
                else:
                    pat.append((c, "C" if any(o["name"] == "aten::cat" for o in x["pre"]) else "-",
                                sum(1 for o in x["post"] if o["name"] == "aten::copy_")))
                    c = 0
            print("  step", s, "copies", ncopy, "flushes", nfl, "trailing", c)
            print("   ", pat)
