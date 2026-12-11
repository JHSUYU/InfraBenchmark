import sys
sys.path.insert(0, '.')
from layout import *
from model import build
from hb import HB
from analyze import writers_for_step, ov

def basis(h, a, b):
    if h.hb(a, b): return 'forced-before'
    if h.hb(b, a): return 'forced-after'
    if a['t_end_us'] < b['t_start_us']: return f"time-before(gap {b['t_start_us']-a['t_end_us']:.1f})"
    if b['t_end_us'] < a['t_start_us']: return f"time-after(gap {a['t_start_us']-b['t_end_us']:.1f})"
    return 'OVERLAP'

def explain_in(r, step, name):
    h = HB(r); M = build(r)
    bl = M[step]; W = writers_for_step(bl)
    for B in bl:
        for n, so, push in B['pushes']:
            if n != name: continue
            if so is None: print('oversize'); return
            lo, hi = so, so + NUMEL[n]
            reader = B['ar'] if B['cat'] is None else B['cat']
            print(f"rank {r} step {step} {name} bucket {B['j']} slot {B['slot']} range [{lo},{hi}) reader {'NCCL' if B['cat'] is None else 'cat'} [{reader['t_start_us']},{reader['t_end_us']}] push [{push['t_start_us']},{push['t_end_us']}]")
            for (ws, wlo, whi, wop, wd) in W:
                if ws != B['slot'] or not ov(lo, hi, wlo, whi): continue
                if wop is push or wop is B['div'] or wop is reader: continue
                print(f"    W {wd} [{wop['t_start_us']},{wop['t_end_us']}] vs push: {basis(h, wop, push)} ; vs reader: {basis(h, wop, reader)}")

def explain_out(r, step, name):
    h = HB(r); M = build(r)
    bl = M[step]; W = writers_for_step(bl)
    for B in bl:
        for n, K in B['keeps']:
            if n != name: continue
            print(f"rank {r} step {step} keep {name} bucket {B['j']} keep [{K['t_start_us']},{K['t_end_us']}] NCCL [{B['ar']['t_start_us']},{B['ar']['t_end_us']}]")
            if B['cat'] is None:
                print('    keep vs NCCL:', basis(h, K, B['ar']))
            else:
                for sp, C in B['copybacks']:
                    print('    copyback', sp, f"[{C['t_start_us']},{C['t_end_us']}]", 'vs NCCL:', basis(h, C, B['ar']))

if __name__ == "__main__":
    kind = sys.argv[1]
    r, step, name = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    (explain_in if kind == 'in' else explain_out)(r, step, name)
