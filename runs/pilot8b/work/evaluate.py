"""Evaluate handed_over / applied status under the model:
   bucket buffer of flush c is reused (same address) by the bucket buffer of chunk c+1 when
   flush c is multi-destination (cat; buffer not recorded on the NCCL stream).
   For single-destination flushes the in-place all_reduce records the buffer on the NCCL stream,
   so it is reused only if the all_reduce had finished before the next allocation (checked).
   TOUCH: how to treat intervals that only touch at an end point ('unknown' or 'ordered').
"""
import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from model import CHUNKS, layout, spans, owners, SIZE
from timing import R, flush_ops, push_ops

TOUCH_UNKNOWN = True
NOTES = []


def before(a, b):
    """a definitely before b (a, b are (st, en))"""
    if TOUCH_UNKNOWN:
        return a[1] < b[0]
    return a[1] <= b[0]


def inter(r1, r2):
    lo, hi = max(r1[0], r2[0]), min(r1[1], r2[1])
    return (lo, hi) if lo < hi else None


def is_multi(c):
    return len(spans(CHUNKS[c - 1])) > 1


def alias_next(r, s, c):
    """does buffer of chunk c+1 reuse buffer of chunk c?"""
    if c >= 9:
        return False
    if is_multi(c):
        return True
    fl, pu = R[r][s]
    f = fl[c - 1]
    last = max([y.get('t_us', y.get('t_submit_us', 0)) for y in f['evs']] + [o['t_submit_us'] for o in f['ops20']])
    nxt = push_ops(r, s, c + 1)[0]
    if f['ar']['t_end_us'] > nxt[2]:
        return False
    return 'maybe'


def handed(r, s, c, T, alias_prev, alias_nxt):
    """status of what rank r handed over for tensor T (in chunk c) in step s"""
    ch = CHUNKS[c - 1]
    L, n = layout(ch)
    reg = L[T]
    pushes = push_ops(r, s, c)
    pT = [p for p in pushes if p[0] == 'push ' + T][0]
    P = (pT[3], pT[4])
    ops, f = flush_ops(r, s, c)
    read = [o for o in ops if o[0] in ('cat', 'AR')][0]
    Rd = (read[3], read[4])
    worst = 'intact'
    why = []
    # writes from previous flush onto the same memory
    if alias_prev:
        pops, _ = flush_ops(r, s, c - 1)
        for o in pops:
            if o[5] in ('W', 'RW') and o[6] is not None and inter(o[6], reg):
                W = (o[3], o[4])
                if before(W, P):
                    continue
                if before(P, W):
                    worst = 'corrupted'
                    why.append(f'{o[0]} {W} after push {P} on {inter(o[6], reg)}')
                else:
                    if worst == 'intact':
                        worst = 'unknown'
                    why.append(f'{o[0]} {W} overlaps push {P} on {inter(o[6], reg)}')
    # writes of the next bucket's gradients onto the same memory
    if alias_nxt:
        for p in push_ops(r, s, c + 1):
            if inter(p[6], reg):
                W = (p[3], p[4])
                if before(Rd, W):
                    continue
                if before(W, Rd):
                    worst = 'corrupted'
                    why.append(f'{p[0]} {W} before read {read[0]} {Rd} on {inter(p[6], reg)}')
                else:
                    if worst == 'intact':
                        worst = 'unknown'
                    why.append(f'{p[0]} {W} overlaps read {read[0]} {Rd} on {inter(p[6], reg)}')
    return worst, why


def owner_path(o, s, c, T, alias_nxt):
    """after the reduction: copy-back (multi) and keep copy on owner o"""
    ch = CHUNKS[c - 1]
    L, n = layout(ch)
    reg = L[T]
    ops, f = flush_ops(o, s, c)
    keep = [x for x in ops if x[0] == 'keep ' + T][0]
    K = (keep[3], keep[4])
    if is_multi(c):
        cbs = [x for x in ops if x[0].startswith('cb[') and inter(x[6], reg)]
        assert cbs
        W0 = (min(x[3] for x in cbs), max(x[4] for x in cbs))
    else:
        ar = [x for x in ops if x[0] == 'AR'][0]
        W0 = (ar[3], ar[4])
    worst = 'correct'
    why = []
    if alias_nxt:
        for p in push_ops(o, s, c + 1):
            if inter(p[6], reg):
                W = (p[3], p[4])
                if before(W, (W0[0], W0[0])) and is_multi(c):
                    continue  # overwritten by copy-back
                if before(K, W):
                    continue
                if before(W0, W) and before(W, K):
                    worst = 'wrong'
                    why.append(f'owner {o}: {p[0]} {W} between result write {W0} and keep {K}')
                else:
                    if worst == 'correct':
                        worst = 'unknown'
                    why.append(f'owner {o}: {p[0]} {W} vs result write {W0} keep {K} undecided')
    return worst, why


def chunk_of(T):
    for i, ch in enumerate(CHUNKS):
        if T in ch:
            return i + 1


def full(s, T, verbose=True):
    c = chunk_of(T)
    res = {}
    for r in range(4):
        ap = alias_next(r, s, c - 1) if c > 1 else False
        an = alias_next(r, s, c)
        st, why = handed(r, s, c, T, ap, an)
        res[r] = (st, why, ap, an)
    owns = [o for (o, a, b) in owners(T)]
    hs = [res[r][0] for r in range(4)]
    if 'corrupted' in hs:
        app = 'wrong'
    elif 'unknown' in hs:
        app = 'unknown'
    else:
        app = 'correct'
    owhy = []
    for o in owns:
        an = alias_next(o, s, c)
        st, why = owner_path(o, s, c, T, an)
        owhy += why
        if st == 'wrong':
            app = 'wrong'
        elif st == 'unknown' and app == 'correct':
            app = 'unknown'
    if verbose:
        print(f'step {s} {T} (chunk {c}, owners {owns}): applied={app}')
        for r in range(4):
            st, why, ap, an = res[r]
            print(f'    rank {r}: handed={st} alias_prev={ap} alias_next={an}')
            for w in why:
                print('         ', w)
        for w in owhy:
            print('         ', w)
    return res, app


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'touch_ordered':
        TOUCH_UNKNOWN = False
    import json
    Q = json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/questions.json'))
    print('=== handed_over')
    for q in Q['handed_over']:
        if q['step'] < 2:
            print(q, '-> not_recorded')
            continue
        res, app = full(q['step'], q['tensor'], verbose=False)
        st, why, ap, an = res[q['rank']]
        print(q, '->', st)
        for w in why:
            print('      ', w)
    print('=== applied')
    for q in Q['applied']:
        if q['step'] < 2:
            print(q, '-> not_recorded')
            continue
        full(q['step'], q['tensor'])
