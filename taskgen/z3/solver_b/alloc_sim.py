"""Simulate PyTorch caching allocator (large pool, stream 7) over the extracted actions.

Model (PyTorch 2.2 CUDACachingAllocator, large pool):
 - best fit: smallest free block with size >= request, ties -> lowest address
 - split if remaining > 1 MiB (allocated part at the low address)
 - free merges with free neighbours in the same segment
 - blocks freed with extra stream uses get an event; they return to the pool (and merge)
   at the first malloc whose host time is >= the event's GPU completion time
 - no fitting block -> new 20 MiB segment (for requests < 10 MiB)
"""
import sys, json
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/p382dbg/../work')
from actions import extract, S, W, T, P

MB = 1048576
SEG = 20 * MB


class Blk:
    __slots__ = ('addr', 'size', 'seg', 'alloc', 'tag', 'done')

    def __init__(self, addr, size, seg, alloc=False, tag=None):
        self.addr, self.size, self.seg, self.alloc, self.tag, self.done = addr, size, seg, alloc, tag, None

    def __repr__(self):
        return f'<{self.tag if self.alloc else ("pend" if self.done is not None else "free")} {self.addr}+{self.size}>'


class Alloc:
    def __init__(self, init):
        # init: list of segments, each list of (size, tag or None)
        self.segs = []
        self.next_addr = 0
        for seg in init:
            self.add_segment(seg)
        self.pending = []

    def add_segment(self, parts, base=None):
        sid = len(self.segs)
        base = self.next_addr if base is None else base
        blocks = []
        a = base
        for size, tag in parts:
            blocks.append(Blk(a, size, sid, alloc=tag is not None, tag=tag))
            a += size
        self.segs.append(blocks)
        self.next_addr = max(self.next_addr, a + 64 * MB)
        return sid

    def find(self, tag):
        for seg in self.segs:
            for b in seg:
                if b.tag == tag and (b.alloc or b.done is not None):
                    return b
        raise KeyError(tag)

    def merge(self, b):
        seg = self.segs[b.seg]
        i = seg.index(b)
        # merge with next
        if i + 1 < len(seg):
            n = seg[i + 1]
            if not n.alloc and n.done is None:
                b.size += n.size
                del seg[i + 1]
        if i > 0:
            p = seg[i - 1]
            if not p.alloc and p.done is None:
                p.size += b.size
                del seg[i]
                return p
        return b

    def process(self, t):
        keep = []
        for b in self.pending:
            if b.done <= t:
                b.done = None
                b.tag = None
                self.merge(b)
            else:
                keep.append(b)
        self.pending = keep

    def malloc(self, size, tag, t):
        self.process(t)
        best = None
        for seg in self.segs:
            for b in seg:
                if not b.alloc and b.done is None and b.size >= size:
                    if best is None or (b.size, b.addr) < (best.size, best.addr):
                        best = b
        if best is None:
            sid = self.add_segment([(SEG, None)])
            best = self.segs[sid][0]
        seg = self.segs[best.seg]
        rem = best.size - size
        if rem > MB:
            i = seg.index(best)
            nb = Blk(best.addr + size, rem, best.seg)
            best.size = size
            seg.insert(i + 1, nb)
        best.alloc = True
        best.tag = tag
        return best

    def free(self, tag, t):
        b = self.find(tag)
        b.alloc = False
        b.tag = None
        return self.merge(b)

    def dfree(self, tag, t, done):
        b = self.find(tag)
        b.alloc = False
        b.done = done
        b.tag = tag + '(pending)'
        self.pending.append(b)


def default_init():
    Pp = P
    return [[(Pp, 'FP16'), (Pp, 'MASTER'), (S, 'Finit'), (SEG - 2 * Pp - S, 'GRADFLAT')], [(SEG, None)]]


def run(rank, init=None, verbose=False):
    recs, acts = extract(rank)
    A = Alloc(init if init is not None else default_init())
    watches = []  # dicts: param, step, lo, hi, copy, claims
    results = []
    for x in acts:
        k = x['kind']
        if k == 'malloc':
            b = A.malloc(x['size'], x['tag'], x['t'])
            lo, hi = b.addr, b.addr + b.size
            for w in watches:
                if w['closed']:
                    continue
                if x['t'] > recs[w['copy']]['t_end_us']:
                    w['closed'] = True
                    continue
                # overlap with unclaimed part
                newun = []
                for (a1, a2) in w['unclaimed']:
                    o1, o2 = max(a1, lo), min(a2, hi)
                    if o1 < o2:
                        w['claims'].append((x['tag'], x.get('op'), o2 - o1))
                        if a1 < o1: newun.append((a1, o1))
                        if o2 < a2: newun.append((o2, a2))
                    else:
                        newun.append((a1, a2))
                w['unclaimed'] = newun
                if not newun:
                    w['closed'] = True
        elif k == 'free':
            b = A.find(x['tag'])
            lo, hi = b.addr, b.addr + b.size
            A.free(x['tag'], x['t'])
            if 'copy' in x:
                watches.append(dict(param=x['param'], step=x['step'], lo=lo, hi=hi, copy=x['copy'], claims=[], unclaimed=[(lo, hi)], closed=False))
        elif k == 'dfree':
            A.dfree(x['tag'], x['t'], x['done'])
    out = []
    for w in watches:
        c = recs[w['copy']]
        verdict = 'correct'
        detail = []
        for tag, op, nbytes in w['claims']:
            if op is None:
                detail.append(f'{tag}(no write)')
                continue
            o = recs[op]
            if o['t_end_us'] < c['t_start_us']:
                v = 'wrong'
            elif o['t_start_us'] > c['t_end_us']:
                v = 'after'
            else:
                v = 'overlap'
            detail.append(f'{tag}@{op}[{o["t_start_us"]},{o["t_end_us"]}]:{v}')
            if v == 'wrong':
                verdict = 'wrong'
            elif v == 'overlap' and verdict != 'wrong':
                verdict = 'unknown'
        out.append(dict(param=w['param'], step=w['step'], verdict=verdict, copy=(c['t_start_us'], c['t_end_us']), detail=detail, addr=w['lo']))
    return out


if __name__ == '__main__':
    rank = int(sys.argv[1])
    for r in run(rank):
        print(r['step'], r['param'], r['verdict'], r['copy'], r['addr'], r['detail'])
