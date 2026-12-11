"""Design study (not shipped): task 3 v3 candidate. The staging buffer becomes the gradient's storage
(grad.data = staging), param.grad is dropped after the copy back to the host, but the upstream list
grads_in_ipg_bucket still holds the gradient tensor object -> every staging of a bucket stays allocated until the end
of reduce_ipg_grads (bucket end). Compare with the naive reading (released per parameter, before the next one is
allocated) and with v2's reading (released after the next one is allocated). Uses off3 timing (approximation: the
reader window is the add only)."""
import collections, os, sys
sys.path.insert(0, "build_dev/offload_task2/solution")
os.environ["APP_DIR"] = "build_dev/offload_task2/environment/data"
import solve as S

cfg = S.config()
size = dict(S.model_parameters())


def buckets_of(rank):
    mine = S.partition_slices(cfg["world"])[rank]
    out, cur, elems = [], [], 0
    for name in S.backward_order(True):
        if elems + size[name] > cfg["bucket"]:
            out.append(cur); cur, elems = [], 0
        cur.append(name); elems += size[name]
    out.append(cur)
    return [[n for n in b if n in mine] for b in out]


def make_mem(rank, mode):
    bks = [b for b in buckets_of(rank) if b]
    def fn(sequence, seg_order=None):
        pool = S.Pool(lambda si: si)
        out, it = [], iter(sequence)
        prev, held = None, []
        n_groups = len(sequence) // sum(len(b) for b in bks)
        for g in range(n_groups):
            for b in bks:
                for p in b:
                    q = next(it); assert q == p
                    if mode == "naive" and prev is not None:
                        pool.free(prev); prev = None
                    where = pool.alloc(4 * size[p])
                    if mode == "v2" and prev is not None:
                        pool.free(prev)
                    if mode == "bucket":
                        held.append(where)
                    else:
                        prev = where
                    out.append((where[0], where[1], 4 * size[p]))
                if mode == "bucket":
                    for w in held: pool.free(w)
                    held = []
        return out, 0, len(pool.segs)
    return fn


real_mem = S.staging_memory
res = {}
for mode in ("bucket", "naive", "v2"):
    kept, handed = {}, {}
    for rank in range(cfg["world"]):
        S.staging_memory = make_mem(rank, mode)
        k, h, _, _ = S.solve_rank(rank, cfg, 50.0, True)
        kept.update(k); handed.update(h)
    res[mode] = (kept, handed)
S.staging_memory = real_mem
rk, rh = res["bucket"]
print("bucket(real) kept", dict(collections.Counter(rk.values())), "handed", dict(collections.Counter(rh.values())))
for mode in ("naive", "v2"):
    k, h = res[mode]
    print(f"{mode:6s} kept", dict(collections.Counter(k.values())), "handed", dict(collections.Counter(h.values())),
          f"| differs from real: kept {sum(k[x] != rk[x] for x in rk)}/{len(rk)} handed {sum(h[x] != rh[x] for x in rh)}/{len(rh)}")
for r in range(cfg["world"]):
    print(r, [len(b) for b in buckets_of(r)])
