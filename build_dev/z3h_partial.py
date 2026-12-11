"""For each rank and step: the highest block with a wrong attention-projection read, and which thirds are wrong."""
import collections, json, sys
sys.path.insert(0, "tracer")
import replay_z3
d = sys.argv[1]
for r in range(4):
    recs = json.load(open(f"{d}/rank{r}.trace.json"))["records"]
    rep, st = replay_z3.replay_rank(recs)
    for s in sorted(rep):
        w = collections.defaultdict(set)
        for p, e in rep[s].items():
            if e["label"] != "correct" and "#" in p:
                w[int(p.split(".")[1])].add(p[-1] + ("?" if e["label"] == "unknown" else ""))
        if w:
            top = max(w)
            partial = {b: "".join(sorted(c)) for b, c in w.items() if c != {"q", "k", "v"}}
            print(f"rank {r} step {s}: top block {top} thirds {''.join(sorted(w[top]))}  partial elsewhere {partial}")
