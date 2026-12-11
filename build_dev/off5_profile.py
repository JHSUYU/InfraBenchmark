"""Per step: how many kept / handed entries are wrong, and how many handed are wrong although the kept sum after
micro-batch 1 was right (the damage happened at the last micro-batch). Uses the replay gold on the internal trace."""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tracer"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "repro", "offload"))
import replay_offload  # noqa: E402

os.environ.setdefault("APP_DIR", "/nonexistent")
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("solve", os.path.join(os.path.dirname(__file__), "..", "taskgen",
                                                                    "offload", "static", "solution", "solve.py"))
solve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve)

trace = sys.argv[1]
accum, steps, world = 3, 6, 4
numel = dict(solve.model_parameters())
parts = solve.partition_slices(world)
per = replay_offload.load_dir(trace, 50.0)
tot = collections.Counter()
for r in range(world):
    owned = {p: (a, a + k) for p, (a, k) in parts[r].items()}
    kept, handed, norms = replay_offload.gold(per[r][0], numel, owned, accum, steps * accum, with_norms=True)
    row = []
    for s in range(steps):
        k0 = sum(kept[(s, 0, p)] == "wrong" for p in owned)
        k1 = sum(kept[(s, 1, p)] == "wrong" for p in owned)
        h = sum(handed[(s, p)] == "wrong" for p in owned)
        hb = sum(handed[(s, p)] == "wrong" and kept[(s, 1, p)] == "correct" for p in owned)
        nw = sum(norms.get((s, p)) == "wrong" for p in owned)
        diff = sum(norms.get((s, p)) != handed[(s, p)] for p in owned)
        row.append(f"s{s}: k0 {k0} k1 {k1} h {h} (last {hb}) n {nw} n!=h {diff}")
        tot["handed_wrong"] += h
        tot["handed_wrong_at_last"] += hb
        tot["norm_differs_from_handed"] += diff
    print(f"rank {r} owns {len(owned)}: " + " | ".join(row))
print(dict(tot))
