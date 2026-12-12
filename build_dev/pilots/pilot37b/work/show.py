import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/work')
from layout import *
from extract import extract
order=push_order(); CH=chunks(order); LAY=[chunk_layout(c) for c in CH]
r=int(sys.argv[1]); s=int(sys.argv[2]); k=int(sys.argv[3])  # chunk k (1-based): show its s20 ops and chunk k+1 pushes
st=extract(r)[s]; c=st['chunks'][k-1]; c2=st['chunks'][k] if k<10 else None
lay,spans,n=LAY[k-1]
print(f'rank {r} step {s} chunk {k} n={n} spans={spans} flush_t={c["flush_t"]}')
for p,(o,sz) in zip([x[0] for x in lay],[(x[1],x[2]) for x in lay]):
    pass
print(' pushes of chunk',k)
for (p,o,sz),op in zip(lay,c['push']): print(f'   P {p:34s} [{o:6d},{o+sz:6d}) {op["t_start_us"]:>12} {op["t_end_us"]:>12}')
for op in c['s20']: print(f'   s20 {op["name"]:14s} {op["t_start_us"]:>12} {op["t_end_us"]:>12} sub={op["t_submit_us"]}')
N=c['nccl']; print(f'   NCCL {N["t_start_us"]} {N["t_end_us"]} sub={N["t_submit_us"]}')
if c2 and k<9:
    lay2,_,_=LAY[k]
    print(' pushes of chunk',k+1, 'flush_t',c2['flush_t'])
    for (p,o,sz),op in zip(lay2,c2['push']): print(f'   P {p:34s} [{o:6d},{o+sz:6d}) {op["t_start_us"]:>12} {op["t_end_us"]:>12}')
    for op in c2['s20'][:2]: print(f'   s20 {op["name"]:14s} {op["t_start_us"]:>12} {op["t_end_us"]:>12}')
