"""Design study for task 3 version 3 (not shipped): how many answers change if a reserve block allocated on the copy
stream at the start of backward() is (a) held until backward() returns (real Python semantics of `_ = ...`),
(b) released at once (naive reading), (c) held until the end of the micro-batch (forgets the epilogue bucket).
Uses the off3 recording's timing and the verified pool model of the reference solution."""
import collections, json, os, sys
sys.path.insert(0, "build_dev/offload_task2/solution")
os.environ["APP_DIR"] = "build_dev/offload_task2/environment/data"
import solve as S

cfg = S.config()
size = dict(S.model_parameters())


def buckets_of(rank, world, bucket_size, nwf=True):
    mine = S.partition_slices(world)[rank]
    out, cur, elems = [], [], 0
    for name in S.backward_order(nwf):
        if elems + size[name] > bucket_size:
            out.append(cur); cur, elems = [], 0
        cur.append(name); elems += size[name]
    out.append(cur)
    return [[n for n in b if n in mine] for b in out]


def memory_with_reserve(rank, reserve_elems, mode):
    """-> function(sequence) giving staging memory like S.staging_memory, with reserve events inserted."""
    bks = buckets_of(rank, cfg["world"], cfg["bucket"])
    last = set(bks[-1])
    order = [n for b in bks for n in b]
    accum, steps = cfg["accum"], cfg["steps"]
    with_add = set(list(range(accum)) + [s * accum + m for s in range(1, steps) for m in range(1, accum)])

    def fn(sequence, seg_order=None):
        pool = S.Pool(lambda si: si)
        out, prev, it = [], None, iter(sequence)
        for m in range(steps * accum):
            res = pool.alloc(4 * reserve_elems) if reserve_elems else None
            if res is not None and mode == "naive":
                pool.free(res); res = None
            if m not in with_add:
                if res is not None:
                    pool.free(res)
                continue
            for p in order:
                q = next(it); assert q == p
                if res is not None and mode == "real" and p in last:
                    pool.free(res); res = None  # backward() returned before the epilogue bucket
                where = pool.alloc(4 * size[p])
                if prev is not None:
                    pool.free(prev)
                out.append((where[0], where[1], 4 * size[p]))
                prev = where
            if res is not None:
                pool.free(res)
        return out, 0, len(pool.segs)
    return fn, bks


real_mem = S.staging_memory
results = {}
for reserve_kind in ("two_largest", "largest", "bucket"):
    for mode in ("real", "naive", "end_of_micro"):
        kept, handed = {}, {}
        for rank in range(cfg["world"]):
            bks = buckets_of(rank, cfg["world"], cfg["bucket"])
            owned = sorted((size[n] for b in bks for n in b), reverse=True)
            R = {"two_largest": owned[0] + owned[1], "largest": owned[0], "bucket": cfg["bucket"]}[reserve_kind]
            fn, _ = memory_with_reserve(rank, R, mode)
            S.staging_memory = fn
            k, h, _, _ = S.solve_rank(rank, cfg, 50.0, True)
            kept.update(k); handed.update(h)
        S.staging_memory = real_mem
        results[(reserve_kind, mode)] = (kept, handed)
base_k, base_h, _, _ = None, None, None, None
for reserve_kind in ("two_largest", "largest", "bucket"):
    rk, rh = results[(reserve_kind, "real")]
    print(reserve_kind, "real:", dict(collections.Counter(rh.values())), "kept", dict(collections.Counter(rk.values())))
    for mode in ("naive", "end_of_micro"):
        k, h = results[(reserve_kind, mode)]
        print(f"   {mode:13s} differs from real on handed {sum(h[x] != rh[x] for x in rh)} kept {sum(k[x] != rk[x] for x in rk)}")
