"""(Task 3 versions 4 and 5) Compare the reference solution's memory-pool model (solve.memory_events +
staging_memory) with the real staging addresses: for every pair of staging buffers of the same micro-step the
overlap and the relative shift must be the same.
usage: check_pool.py RUN/bug_traced/trace [world] [extra MEMORY_RULES as json]"""
import json, sys
sys.path.insert(0, "taskgen/offload/static/solution"); sys.path.insert(0, "tracer")
import solve as s
from replay_offload import _is_h2d
run = sys.argv[1]
world = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rules = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
ACCUM, BUCKET = 3, 600000
total = 0
for rank in range(world):
    recs = json.load(open(f"{run}/rank{rank}.trace.json"))["records"]
    h2d = sorted([r for r in recs if r["type"] == "op" and _is_h2d(r)], key=lambda r: r["seq"])
    bks = s.buckets(BUCKET, rank, world)
    pre = s.prefetch_list(BUCKET, rank, world)
    epi = s.last_bucket_after_backward(BUCKET, rank, world)
    micros = sorted({r["micro"] for r in h2d})
    plan = [(m, m % ACCUM == ACCUM - 1, bks, pre if m > 0 else [], epi) for m in micros]
    # the prefetched copies seen in the trace must be the ones the source says
    for m in micros:
        first = [r["op_param"] for r in h2d if r["micro"] == m][:len(plan[micros.index(m)][3])]
        assert first == plan[micros.index(m)][3], (rank, m, first)
    where, ties, nseg = s.staging_memory(s.memory_events(plan, **rules))
    mem = [where[(r["micro"], r["op_param"])] for r in h2d]
    real = [tuple(r["writes"][0]) for r in h2d]

    def ov(a, b):
        if a[0] != b[0] or a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1]:
            return None
        return (max(a[1], b[1]) - a[1], min(a[1] + a[2], b[1] + b[2]) - a[1], a[1] - b[1])
    pairs = bad = nreal = 0
    for i in range(len(h2d)):
        for j in range(i + 1, len(h2d)):
            if h2d[j]["micro"] != h2d[i]["micro"]:
                continue
            pairs += 1
            nreal += ov(real[i], real[j]) is not None
            if ov(mem[i], mem[j]) != ov(real[i], real[j]):
                bad += 1
                if bad <= 3:
                    print("  differs", h2d[i]["micro"], h2d[i]["op_param"], h2d[j]["op_param"], mem[i], mem[j], real[i], real[j])
    total += bad
    print(f"rank {rank}: copies {len(h2d)} prefetched/micro {len(pre)} pairs {pairs} overlapping(real) {nreal} "
          f"differ {bad} ties {ties} segments {nseg}")
print("total differing pairs", total)
