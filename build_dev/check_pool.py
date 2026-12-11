"""(Task 3 version 4: staging buffers are released at the end of each bucket, those of the last micro-batch of a step at the end of step(), when the norm views are dropped.) Compare the reference solution's memory-pool model with the real staging addresses: for every pair of
staging buffers (within the same micro-step) the overlap and the relative shift must be the same."""
import json, sys
sys.path.insert(0, "taskgen/offload/static/solution"); sys.path.insert(0, "tracer")
import solve as s
from replay_offload import _fn
run = sys.argv[1]
for rank in range(4):
    recs = json.load(open(f"{run}/rank{rank}.trace.json"))["records"]
    h2d = sorted([r for r in recs if r["type"] == "op" and r["name"] == "aten::copy_" and _fn(r) == "accumulate_gradients" and "op_param" in r], key=lambda r: r["seq"])
    groups = []  # buckets in allocation order (internal field bucket_params + micro-step)
    for r in h2d:
        key = (r.get("micro"), tuple(r["bucket_params"]))
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(r["op_param"])
    mem, ties, nseg = s.staging_memory([(g, k[0] % 3 == 2) for k, g in groups])
    real = [tuple(r["writes"][0]) for r in h2d]
    def ov(a, b):
        if a[0] != b[0] or a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1]:
            return None
        return (max(a[1], b[1]) - a[1], min(a[1] + a[2], b[1] + b[2]) - a[1], a[1] - b[1])
    pairs = bad = 0
    for i in range(len(h2d)):
        for j in range(i + 1, len(h2d)):
            if h2d[j].get("micro") != h2d[i].get("micro"):
                break
            pairs += 1
            if ov(mem[i], mem[j]) != ov(real[i], real[j]):
                bad += 1
                if bad <= 3:
                    print("  differs", i, j, h2d[i]["op_param"], h2d[j]["op_param"], mem[i], mem[j], real[i], real[j])
    print(f"rank {rank}: copies {len(h2d)} pairs {pairs} overlapping(real) "
          f"{sum(1 for i in range(len(h2d)) for j in range(i+1, len(h2d)) if h2d[j].get('micro') == h2d[i].get('micro') and ov(real[i], real[j]))} "
          f"differ {bad} ties {ties} segments {nseg}")
