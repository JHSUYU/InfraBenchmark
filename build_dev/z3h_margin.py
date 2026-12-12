"""Version 11 fairness check, part 2: blocks freed with a pending reduce-stream use become free only once the
reduce stream has passed the point of the free. For every such delayed free, would the overwrite relations of the
copied gradients change if it had come one large allocation earlier or later? If so, how far apart in time were
the two events (the reader has to decide that order from the trace's times)?   usage: z3h_margin.py RUN"""
import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3h_allocsim import Sim, SMALL  # noqa: E402

def relation(ev, real_segs):
    """ev: list of (original index, event). Returns {original index of a copied gradient's allocation: original
    index of the first later allocation that overlaps it}."""
    sim = Sim(); live, where = {}, {}
    for i, e in ev:
        if e["action"] == "alloc":
            if any(a <= e["addr"] < a + s for a, s in real_segs):
                live[e["addr"]] = sim.alloc(e["size"]); where[i] = live[e["addr"]] + (e["size"],)
            else:
                live[e["addr"]] = "foreign"
        elif e["action"] == "free_completed":
            w = live.pop(e["addr"])
            if w != "foreign":
                sim.free(*w)
    # copied gradients: freed at once (free_completed right after free_requested), size of fc weights
    rel = {}
    order = [i for i, _ in ev if i in where]
    for n, i in enumerate(order):
        if i not in QUICK:
            continue
        sid, off, size = where[i]
        rel[i] = next((j for j in order[n + 1:] if where[j][0] == sid and where[j][1] < off + size
                       and off < where[j][1] + where[j][2]), None)
    return rel

run = sys.argv[1]
for rank in range(4):
    tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
    ev = [e for t in tr if t for e in t if e["stream"] == 0 and e["size"] > SMALL and e["action"] != "segment_alloc"]
    segs = [(e["addr"], e["size"]) for t in tr if t for e in t if e["stream"] == 0 and e["action"] == "segment_alloc" and e["size"] > SMALL]
    # allocations of copied gradients: their block was freed at once (free_completed right after free_requested)
    QUICK = set()
    last_alloc = {}
    for i, e in enumerate(ev):
        if e["action"] == "alloc":
            last_alloc[e["addr"]] = i
        if e["action"] == "free_requested" and i + 1 < len(ev) and ev[i + 1]["action"] == "free_completed" \
                and ev[i + 1]["addr"] == e["addr"]:
            QUICK.add(last_alloc[e["addr"]])
    iev = list(enumerate(ev))
    base = relation(iev, segs)
    margins = []
    for k, e in enumerate(ev):
        if e["action"] != "free_completed" or ev[k - 1]["action"] == "free_requested" and ev[k - 1]["addr"] == e["addr"]:
            continue
        allocs_before = [i for i in range(k) if ev[i]["action"] == "alloc"]
        allocs_after = [i for i in range(k + 1, len(ev)) if ev[i]["action"] == "alloc"]
        for a, sign in ((allocs_before[-1] if allocs_before else None, -1), (allocs_after[0] if allocs_after else None, 1)):
            if a is None:
                continue
            if ev[a]["addr"] == e["addr"]:
                continue  # the block's own allocation
            ev2 = list(iev); f = ev2.pop(k)
            ev2.insert(a, f)  # earlier: right before alloc a; later (a > k): right after alloc a
            rel = relation(ev2, segs)
            if rel != base:
                margins.append(abs(f[1]["time_us"] - ev[a]["time_us"]) / 1000)
    print(f"rank {rank}: delayed frees whose order against a neighbouring large allocation matters: {len(margins)}; "
          f"smallest time apart {min(margins) if margins else None} ms; all: {sorted(round(m, 1) for m in margins)[:12]}")
