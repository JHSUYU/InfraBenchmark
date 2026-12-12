"""For the graded entries of a built task 2: the label under every pool variant (tracer/pool_z3.py) next to gold.
usage: z3k_graded_variants.py RUN TASK_DIR"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3k_naive import analyse  # noqa: E402
run, task = sys.argv[1], sys.argv[2]
gold = json.load(open(os.path.join(task, "tests", "gold.json")))
lab = {r: analyse(run, r)[0] for r in range(4)}
kinds = sorted(next(iter(lab[0].values())))
for e in gold["local_gradient"]:
    k = (e["step"], e["tensor"])
    v = lab[e["rank"]].get(k)
    print("local", e["rank"], k, e["accepted"], v if v is None else {x: v[x] for x in kinds if v[x] != v["gold"]})
for e in gold["applied"]:
    k = (e["step"], e["tensor"])
    agg = {}
    for x in kinds:
        vs = [lab[r][k][x] for r in range(4) if k in lab[r]]
        agg[x] = "wrong" if "wrong" in vs else "unknown" if "unknown" in vs else "correct"
    print("applied", k, e["accepted"], {x: agg[x] for x in kinds if agg[x] != agg["gold"]})
