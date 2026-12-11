import sys
sys.path.insert(0, '.')
from layout import *
from parse import parse_rank

def build(r, order=None, steps=range(2, 8)):
    order = order or push_order()
    B = buckets(order)
    P = parse_rank(r, order)
    res = {}
    for step in steps:
        ev = P[step]['events']
        pushes = [e[1] for e in ev if e[0] == 'push']
        flushes = [e[1] for e in ev if e[0] == 'flush']
        assert len(pushes) == 76 and len(flushes) == 32
        # assign pushes to params in order (tok has no push)
        pmap = {}
        pi = 0
        for name in order:
            if NUMEL[name] > CHUNK: continue
            pmap[name] = pushes[pi]; pi += 1
        # check the interleaving: all pushes of bucket j come before flush j start and after flush j-1
        bl = []
        first_keep_done = False
        for j, b in enumerate(B):
            f = flushes[j]
            for name, so in b['params']:
                if so is None: continue
                assert pmap[name]['seq'] < f['start_seq'], (r, step, j, name)
                if j > 0:
                    assert pmap[name]['seq'] > flushes[j-1]['start_seq'], (r, step, j, name)
            multi = len(b['spans']) > 1
            assert (f['cat'] is not None) == multi, (r, step, j, f['cat'], b['spans'])
            ncb = sum(1 for s in b['spans'] if s[0] == r) if multi else 0
            owned = [n for n, _ in b['params'] if owned_by(n, r)]
            post = list(f['post'])
            names = [d['name'] for d in post]
            exp = ['aten::copy_'] * ncb + (['aten::empty'] if owned and not first_keep_done else []) + ['aten::copy_'] * len(owned)
            assert names == exp, (r, step, j, names, exp)
            cbs = post[:ncb]
            keeps = post[len(post) - len(owned):] if owned else []
            if owned: first_keep_done = True
            myspans = [s for s in b['spans'] if s[0] == r] if multi else []
            bl.append(dict(j=j, slot=j % 2, b=b, flush=f, div=f['div'], cat=f['cat'], ar=f['ar'],
                           copybacks=list(zip(myspans, cbs)), keeps=list(zip(owned, keeps)),
                           pushes=[(n, so, pmap.get(n)) for n, so in b['params']]))
        res[step] = bl
    return res

if __name__ == "__main__":
    for r in range(4):
        M = build(r)
        print("rank", r, "ok")
