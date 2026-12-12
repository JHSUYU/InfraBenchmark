import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
from alloc_sim import *
def show(rank, steps_to_show, init=None):
    recs, acts = extract(rank)
    A = Alloc(init if init is not None else default_init())
    base = 0
    for x in acts:
        k=x['kind']
        if k=='malloc':
            npend=len(A.pending)
            A.process(x['t'])
            ret=npend-len(A.pending)
            b=A.malloc(x['size'],x['tag'],x['t'])
            if x['step'] in steps_to_show:
                print(f"{x['t']:.1f} MALLOC {x['tag']:<40s} size={x['size']} -> addr {b.addr} (returned {ret})")
        elif k=='free':
            b=A.find(x['tag']); a=b.addr
            m=A.free(x['tag'],x['t'])
            if x['step'] in steps_to_show:
                print(f"{x['t']:.1f} FREE   {x['tag']:<40s} addr {a} -> free block {m.addr}+{m.size}")
        else:
            b=A.find(x['tag'])
            A.dfree(x['tag'],x['t'],x['done'])
            if x['step'] in steps_to_show:
                print(f"{x['t']:.1f} DFREE  {x['tag']:<40s} addr {b.addr} done@{x['done']}")
        if x['step'] in steps_to_show and k!='malloc' and False:
            pass
show(int(sys.argv[1]), [int(s) for s in sys.argv[2].split(',')])
