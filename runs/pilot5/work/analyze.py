import sys, json
sys.path.insert(0, '.')
from layout import *
from model import build
from hb import HB

EDGE = []  # record touching-endpoint cases

def rel(h, a, b):
    r = h.rel(a, b)
    if r != 'unknown':
        # flag cases decided only by strict time with equality-adjacent margins
        pass
    else:
        pass
    if r == 'unknown' and not h.hb(a, b) and not h.hb(b, a):
        if a['t_end_us'] == b['t_start_us'] or b['t_end_us'] == a['t_start_us']:
            EDGE.append((a['seq'], b['seq']))
    return r

def ov(a0, a1, b0, b1):
    return max(a0, b0) < min(a1, b1)

def writers_for_step(bl):
    """list of (slot, lo, hi, op, desc) writes on slot buffers"""
    W = []
    for B in bl:
        s = B['slot']; b = B['b']
        if b['oversize']:
            continue
        for name, so, op in B['pushes']:
            W.append((s, so, so + NUMEL[name], op, ('push', B['j'], name)))
        W.append((s, 0, b['numel'], B['div'], ('div', B['j'])))
        if B['cat'] is None:
            W.append((s, 0, b['numel'], B['ar'], ('nccl', B['j'])))
        for (dst, off, n), op in B['copybacks']:
            W.append((s, off, off + n, op, ('copyback', B['j'])))
    return W

def analyze_rank(r, order=None):
    h = HB(r)
    M = build(r, order)
    res_in = {}   # (step, name) -> (status, details)
    res_out = {}  # (step, name) -> (status, details) for owner rank r
    for step, bl in M.items():
        W = writers_for_step(bl)
        for B in bl:
            b = B['b']; s = B['slot']; j = B['j']
            for name, so, push in B['pushes']:
                if so is None:
                    res_in[(step, name)] = ('intact', 'oversize')
                    continue
                lo, hi = so, so + NUMEL[name]
                reader = B['ar'] if B['cat'] is None else B['cat']
                st = 'intact'; det = []
                for (ws, wlo, whi, wop, wd) in W:
                    if ws != s or not ov(lo, hi, wlo, whi): continue
                    if wop is push or wop is B['div'] or wop is reader: continue
                    rp = rel(h, wop, push)
                    if rp == 'before': continue
                    rr = rel(h, wop, reader)
                    if rr == 'after': continue
                    if rp == 'after' and rr == 'before':
                        st = 'corrupted'; det.append(('DEF', wd, max(lo, wlo) - lo, min(hi, whi) - lo))
                    else:
                        if st != 'corrupted': st = 'unknown'
                        det.append(('POS', wd, rp, rr, max(lo, wlo) - lo, min(hi, whi) - lo))
                res_in[(step, name)] = (st, det)
            # outputs
            for name, K in B['keeps']:
                ow = [x for x in owners(name) if x[0] == r][0]
                if b['oversize']:
                    rk = rel(h, K, B['ar'])
                    st = {'before': 'bad', 'after': 'ok', 'unknown': 'unknown'}[rk]
                    res_out[(step, name)] = (st, [('keep_vs_nccl', rk)])
                    continue
                so = dict((n, o) for n, o, _ in B['pushes'])[name]
                lo, hi = so + ow[1], so + ow[1] + ow[2]
                det = []
                if B['cat'] is None:
                    src = B['ar']
                    rk = rel(h, K, B['ar'])
                    st = {'before': 'bad', 'after': 'ok', 'unknown': 'unknown'}[rk]
                    det.append(('keep_vs_nccl', rk))
                else:
                    # find copyback covering lo..hi
                    cbs = [(sp, op) for sp, op in B['copybacks'] if sp[1] <= lo and hi <= sp[1] + sp[2]]
                    assert len(cbs) == 1, (r, step, name, B['copybacks'], lo, hi)
                    (sp, C) = cbs[0]
                    src = C
                    rc = rel(h, C, B['ar'])
                    st = {'before': 'bad', 'after': 'ok', 'unknown': 'unknown'}[rc]
                    det.append(('copyback_vs_nccl', rc))
                # clobbering writes between src and K
                for (ws, wlo, whi, wop, wd) in W:
                    if ws != s or not ov(lo, hi, wlo, whi): continue
                    if wop is src or wop is K: continue
                    if B['cat'] is not None and wop is B['ar']: continue
                    r1 = rel(h, wop, src)
                    if r1 == 'before': continue
                    r2 = rel(h, wop, K)
                    if r2 == 'after': continue
                    if r1 == 'after' and r2 == 'before':
                        det.append(('CLOB_DEF', wd))
                        st = 'bad'
                    else:
                        det.append(('CLOB_POS', wd, r1, r2))
                        if st == 'ok': st = 'unknown'
                res_out[(step, name)] = (st, det)
    return res_in, res_out

if __name__ == "__main__":
    ALL = {}
    for r in range(4):
        ri, ro = analyze_rank(r)
        ALL[r] = (ri, ro)
    import pickle
    pickle.dump(ALL, open('all.pkl', 'wb'))
    from collections import Counter
    for r in range(4):
        ri, ro = ALL[r]
        print(r, 'in', Counter(v[0] for v in ri.values()), 'out', Counter(v[0] for v in ro.values()))
    print('edge cases', len(EDGE), EDGE[:20])
