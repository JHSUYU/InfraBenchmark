"""Version 12 fairness check: blocks freed with a pending stream use (bucket buffers, the attention projections'
gradients) become free only once the reduce stream (and the reduce-scatter's stream) has passed the point of the
free; PyTorch notices that at its next allocation. The reader works this order out from the trace's times. For
every such delayed free (tracer/pool_z3.close_moves, any margin): would a graded answer change if the free had
come one large allocation earlier or later, and how far apart in time were the GPU finishing the work before the
free and that allocation? Applied answers are judged over all ranks (wrong if any rank is wrong).

usage: z3k_margin.py RUN TASK_DIR     (TASK_DIR/tests/gold.json: which entries are graded)"""
import collections, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tracer"))
from pool_z3 import belief_labels, close_moves  # noqa: E402

run, task = sys.argv[1], sys.argv[2]
gold = json.load(open(os.path.join(task, "tests", "gold.json")))
local = [(e["rank"], e["step"], e["tensor"]) for e in gold["local_gradient"] if e["graded"]]
applied = [(e["step"], e["tensor"]) for e in gold["applied"] if e["graded"]]
tdir = os.path.join(run, "bug_traced", "trace")
labs, infos = {}, {}
for rank in range(4):
    recs = json.load(open(os.path.join(tdir, f"rank{rank}.trace.json")))["records"]
    moves, infos[rank] = close_moves(recs, 1e12)
    labs[rank] = belief_labels(tdir, rank, recs, (0.0,), extra_orders=moves)[0]


def lab(rank, name, k):
    return labs[rank][name].get(k, {0.0: "correct"})[0.0] if name in labs[rank] else None


worst = []
for rank in range(4):
    for name, (margin, size) in infos[rank].items():
        for r, s, p in local:
            if r == rank and (s, p) in labs[rank]["real"] and lab(rank, name, (s, p)) != lab(rank, "real", (s, p)):
                worst.append((margin, rank, name, ("local", r, s, p)))
        for s, p in applied:
            if (s, p) not in labs[rank]["real"]:
                continue
            real = ["wrong" if any(lab(q, "real", (s, p)) == "wrong" for q in range(4)) else "correct"]
            moved = ["wrong" if any(lab(q, name if q == rank else "real", (s, p)) == "wrong" for q in range(4))
                     else "correct"]
            if real != moved:
                worst.append((margin, rank, name, ("applied", s, p)))
worst.sort()
print(f"moves that change a graded answer: {len(worst)}")
for m, rank, name, q in worst[:10]:
    print(f"   margin {m / 1000:8.3f} ms  rank {rank}  {name}  changes {q}")
