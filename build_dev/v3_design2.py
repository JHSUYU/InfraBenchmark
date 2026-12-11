"""Design study (not shipped): task 3 with a cache release (torch.cuda.empty_cache) at the optimizer step or at every
micro-batch end. How many answers differ from the reading without it? Uses off3 timing and the verified pool model."""
import collections, os, sys
sys.path.insert(0, "build_dev/offload_task2/solution")
os.environ["APP_DIR"] = "build_dev/offload_task2/environment/data"
import solve as S

cfg = S.config()
size = dict(S.model_parameters())
accum, steps = cfg["accum"], cfg["steps"]
with_add = list(range(accum)) + [s * accum + m for s in range(1, steps) for m in range(1, accum)]


class ReleasingPool(S.Pool):
    def release(self):
        for seg in self.segs:
            if seg[0] != "dead" and len(seg[1]) == 1 and not seg[1][0][2]:
                seg[0] = "dead"


def memory(when):
    def fn(sequence, seg_order=None):
        n = len(sequence) // len(with_add)
        pool = ReleasingPool(lambda si: si)
        out, prev, k = [], None, 0
        last_m = None
        for m in with_add:
            if last_m is not None and (when == "micro" or (when == "step" and m // accum != last_m // accum)):
                pool.release()
            for p in sequence[k:k + n]:
                where = pool.alloc(4 * size[p])
                if prev is not None:
                    pool.free(prev)
                out.append((where[0], where[1], 4 * size[p]))
                prev = where
            k += n
            last_m = m
        return out, pool.ties, len(pool.segs)
    return fn


real = S.staging_memory
res = {}
for when in ("none", "step", "micro"):
    S.staging_memory = real if when == "none" else memory(when)
    kept, handed, ties = {}, {}, 0
    for rank in range(cfg["world"]):
        k, h, t, _ = S.solve_rank(rank, cfg, 50.0, True)
        kept.update(k); handed.update(h); ties += t
    res[when] = (kept, handed)
    print(when, "ties", ties, "handed", dict(collections.Counter(handed.values())), "kept", dict(collections.Counter(kept.values())))
S.staging_memory = real
for when in ("step", "micro"):
    k, h = res[when]; k0, h0 = res["none"]
    print(f"{when}: differs from no-release on handed {sum(h[x] != h0[x] for x in h)} / {len(h)}, kept {sum(k[x] != k0[x] for x in k)} / {len(k)}")
