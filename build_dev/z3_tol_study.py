"""Relative differences (max |actual - reference| / max |reference|) of every local gradient of a validation run,
split by the replay's label: is there a tolerance that separates rounding from damage?"""
import collections, sys
sys.path.insert(0, "tracer")
import replay_z3
tdir, vdir = sys.argv[1], sys.argv[2]
per_rank = replay_z3.load_dir(tdir, replay_z3.DEFAULT_GAP_US)
world = len(per_rank)
steps = max(s for r in per_rank for s in per_rank[r][0]) + 1
ref, data = replay_z3.reference_grads(vdir, world, steps)
by = collections.defaultdict(list)
for r in range(world):
    rep = per_rank[r][0]
    for s in range(steps):
        gold = replay_z3.grad_labels({p: e["label"] for p, e in rep.get(s, {}).items()}, step=s)
        for n, g in ref[(r, s)].items():
            d = (data[r]["local"][s][n] - g).abs().max().item() / max(g.abs().max().item(), 1e-12)
            by[gold[n]].append((d, r, s, n))
for k, v in by.items():
    v.sort()
    print(k, len(v), "smallest", [f"{x[0]:.2e}" for x in v[:5]], "largest", [f"{x[0]:.2e}" for x in v[-5:]])
    if k == "correct":
        print("   largest correct:", v[-3:])
    if k == "wrong":
        print("   smallest wrong:", v[:3])
