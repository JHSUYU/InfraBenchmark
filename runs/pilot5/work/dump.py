import sys
sys.path.insert(0, '.')
from model import build
r = int(sys.argv[1]); step = int(sys.argv[2]); js = [int(x) for x in sys.argv[3].split(',')]
M = build(r)
def iv(d): return f"seq{d['seq']:5d} s{d['stream']} [{d['t_start_us']:.1f}, {d['t_end_us']:.1f}]" if d else '-'
for B in M[step]:
    if B['j'] not in js: continue
    print(f"bucket {B['j']} slot {B['slot']} numel {B['b']['numel']} spans {B['b']['spans']}")
    for n, so, op in B['pushes']:
        print(f"   push {n:35s} off {so} {iv(op)}")
    print(f"   div  {iv(B['div'])}")
    print(f"   cat  {iv(B['cat'])}")
    print(f"   NCCL {iv(B['ar'])}")
    for sp, op in B['copybacks']: print(f"   cb   {sp} {iv(op)}")
    for n, op in B['keeps']: print(f"   keep {n:35s} {iv(op)}")
