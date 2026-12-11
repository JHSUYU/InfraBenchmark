"""Design study (not shipped): task 3 with the allocator option roundup_power2_divisions set (PyTorch 2.2.2
round_size / roundup_power2_next_division). How many answers differ from the reading without it?"""
import collections, os, sys
sys.path.insert(0, "build_dev/offload_task2/solution")
os.environ["APP_DIR"] = "build_dev/offload_task2/environment/data"
import solve as S

cfg = S.config()


def round_size(size, divisions):
    if size < S.K_MIN_BLOCK:
        return S.K_MIN_BLOCK
    if divisions > 0 and size > S.K_MIN_BLOCK * divisions:
        if size <= 4 or divisions <= 1 or size & (size - 1) == 0:
            return size
        floor = 1 << (size.bit_length() - 1)
        step = floor >> (divisions.bit_length() - 1)
        if step == 0:
            return floor << 1
        r = size & ~(step - 1)
        return size if r == size else r + step
    return -(-size // S.K_MIN_BLOCK) * S.K_MIN_BLOCK


class RoundingPool(S.Pool):
    divisions = 0

    def alloc(self, nbytes):
        return orig_pool.alloc(self, round_size(nbytes, self.divisions) if nbytes >= S.K_MIN_BLOCK else nbytes)


orig_pool = S.Pool
res = {}
for d in (0, 2, 4, 8):
    RoundingPool.divisions = d
    S.Pool = RoundingPool
    kept, handed, ties = {}, {}, 0
    for rank in range(cfg["world"]):
        k, h, t, _ = S.solve_rank(rank, cfg, 50.0, True)
        kept.update(k); handed.update(h); ties += t
    res[d] = (kept, handed)
    print("divisions", d, "ties", ties, "handed", dict(collections.Counter(handed.values())),
          "kept", dict(collections.Counter(kept.values())))
S.Pool = orig_pool
k0, h0 = res[0]
for d in (2, 4, 8):
    k, h = res[d]
    print(f"divisions {d}: differs from plain on handed {sum(h[x] != h0[x] for x in h)}/{len(h)}, "
          f"kept {sum(k[x] != k0[x] for x in k)}/{len(k)}")
print([(n, 4 * s, round_size(4 * s, 2)) for n, s in S.model_parameters() if round_size(4 * s, 2) != -(-4 * s // 512) * 512][:12])
