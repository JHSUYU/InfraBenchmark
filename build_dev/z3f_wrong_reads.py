"""List the wrong reads per rank and step of a task 2 recording (runs/X/bug_traced/trace)."""
import collections, json, sys
sys.path.insert(0, "tracer")
import replay_z3
d = sys.argv[1]
for r in range(4):
    recs = json.load(open(f"{d}/rank{r}.trace.json"))["records"]
    rep, st = replay_z3.replay_rank(recs)
    wrong = collections.defaultdict(list)
    for s in sorted(rep):
        for p, e in rep[s].items():
            if e["label"] != "correct":
                wrong[s].append(e["label"][0] + ":" + p.replace("blocks.", "b").replace(".attn.in_proj_weight", ".ip").replace(".weight", ""))
    print("rank", r, dict(st))
    for s in sorted(wrong): print("   step", s, sorted(wrong[s]))
