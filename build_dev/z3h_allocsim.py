"""Version 11 fairness check: does PyTorch's caching allocator place the compute stream's large blocks where a
simulation from sizes and order alone (no addresses) says?

Simulated: one 20 MiB segment per need (requests of 1-10 MiB; larger: rounded up to 2 MiB, own segment), best fit
(smallest free block that is large enough, then lowest address), split only if more than 1 MiB would remain, free
blocks merged with free neighbours. A block freed with a pending stream use (record_stream) becomes free at its
"free_completed" event, in the order of the log. Blocks the log never allocated during the recording (they come
from before the recording) are treated as one separate pre-existing pool: an allocation that the real allocator
put there is put there in the simulation too ("foreign"), and is checked only for staying outside the segments.

usage: z3h_allocsim.py RUN RANK
Prints, per allocation in a segment that the recording created, simulated vs real offset; and the count of
differences.
"""
import os
import pickle
import sys

MB = 1 << 20
SMALL = 1 << 20  # kSmallSize
LARGE_SEG = 20 * MB  # kLargeBuffer
MIN_LARGE_ALLOC = 10 * MB
ROUND_LARGE = 2 * MB


class Seg:
    def __init__(self, sid, size):
        self.sid, self.size = sid, size
        self.blocks = [[0, size, False]]  # [offset, size, allocated]

    def free_blocks(self):
        return [(b[1], self.sid, b[0]) for b in self.blocks if not b[2]]


class Sim:
    def __init__(self):
        self.segs = []

    def alloc(self, size):
        cands = [fb for s in self.segs for fb in s.free_blocks() if fb[0] >= size]
        if not cands:
            seg_size = LARGE_SEG if size < MIN_LARGE_ALLOC else -(-size // ROUND_LARGE) * ROUND_LARGE
            self.segs.append(Seg(len(self.segs), seg_size))
            cands = self.segs[-1].free_blocks()
        # best fit: smallest block, then lowest address (segments in creation order stand in for addresses)
        bsize, sid, off = min(cands)
        seg = self.segs[sid]
        i = next(i for i, b in enumerate(seg.blocks) if b[0] == off)
        if bsize - size > SMALL:
            seg.blocks[i:i + 1] = [[off, size, True], [off + size, bsize - size, False]]
        else:
            seg.blocks[i][2] = True
        return sid, off

    def free(self, sid, off):
        seg = self.segs[sid]
        i = next(i for i, b in enumerate(seg.blocks) if b[0] == off)
        assert seg.blocks[i][2]
        seg.blocks[i][2] = False
        if i + 1 < len(seg.blocks) and not seg.blocks[i + 1][2]:
            seg.blocks[i][1] += seg.blocks[i + 1][1]
            del seg.blocks[i + 1]
        if i > 0 and not seg.blocks[i - 1][2]:
            seg.blocks[i - 1][1] += seg.blocks[i][1]
            del seg.blocks[i]


def main():
    run, rank = sys.argv[1], int(sys.argv[2])
    tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
    ev = [e for t in tr if t for e in t if e["stream"] == 0 and e["size"] > SMALL]
    real_segs = [(e["addr"], e["size"]) for e in ev if e["action"] == "segment_alloc"]

    def real_where(addr):
        for i, (a, s) in enumerate(real_segs):
            if a <= addr < a + s:
                return i, addr - a
        return None

    sim = Sim()
    seg_map = {}  # simulated segment id -> real segment index
    live = {}  # real address -> simulated (sid, off) or "foreign"
    n = bad = foreign = 0
    for e in ev:
        if e["action"] == "segment_alloc":
            continue
        if e["action"] == "alloc":
            rw = real_where(e["addr"])
            if rw is None:
                live[e["addr"]] = "foreign"
                foreign += 1
                continue
            sid, off = sim.alloc(e["size"])
            seg_map.setdefault(sid, rw[0])
            n += 1
            if (seg_map[sid], off) != rw:
                bad += 1
                if bad <= 10:
                    print(f"DIFF size {e['size'] / MB:.3f} sim seg{seg_map[sid]}+{off / MB:.3f} real seg{rw[0]}+{rw[1] / MB:.3f}")
            live[e["addr"]] = (sid, off)
        elif e["action"] == "free_completed":
            w = live.pop(e["addr"])
            if w != "foreign":
                sim.free(*w)
    print(f"rank {rank}: allocations in recorded segments {n}, simulated offset differs {bad}; in older blocks {foreign}")


if __name__ == "__main__":
    main()


def overwriter_relation(run, rank, place_foreign_in_sim):
    """For every block freed without a pending stream use (free_completed right after free_requested), the index of
    the first later allocation that overlaps it (in the log's numbering). With place_foreign_in_sim, the blocks
    the real allocator took from before the recording are simulated as well (the reader does not know them)."""
    tr = pickle.load(open(os.path.join(run, "bug_validate", "validate", f"rank{rank}.allocator.pickle"), "rb"))
    ev = [e for t in tr if t for e in t if e["stream"] == 0 and e["size"] > SMALL]
    real_segs = [(e["addr"], e["size"]) for e in ev if e["action"] == "segment_alloc"]
    sim = Sim()
    live, where = {}, {}
    for i, e in enumerate(ev):
        if e["action"] == "alloc":
            inside = any(a <= e["addr"] < a + s for a, s in real_segs)
            if inside or place_foreign_in_sim:
                sid, off = sim.alloc(e["size"])
                live[e["addr"]] = (sid, off)
                where[i] = (sid, off, e["size"])
            else:
                live[e["addr"]] = "foreign"
        elif e["action"] == "free_completed":
            w = live.pop(e["addr"])
            if w != "foreign":
                sim.free(*w)
    rel = {}
    allocs = sorted(where)
    for i in allocs:
        sid, off, size = where[i]
        for j in allocs:
            if j > i and where[j][0] == sid and where[j][1] < off + size and off < where[j][1] + where[j][2]:
                rel[i] = j
                break
    return rel


if __name__ == "__main__" and len(sys.argv) > 3:
    for r in range(4):
        a = overwriter_relation(sys.argv[1], r, False)
        b = overwriter_relation(sys.argv[1], r, True)
        diff = [i for i in a if a.get(i) != b.get(i)]
        print(f"rank {r}: first overlapping later allocation differs for {len(diff)} of {len(a)} blocks", diff[:10])
