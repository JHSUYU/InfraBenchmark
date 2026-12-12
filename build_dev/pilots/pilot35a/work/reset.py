import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from flip import Pool3, realA, events, FB
for r in range(4):
    L,ev=events(r)
    P=Pool3(realA,frozenset())
    for t,k,name,size,info in ev:
        if k=='alloc':
            P.cur=name
            P.malloc(name,size,t)
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
            if 'buf0' in name or name.startswith('T1_'):
                print(r,name.split('#')[0],' | '.join(' '.join(f"{b.state[0]}{round(b.size/FB,2)}" for b in seg) for seg in P.segs), 'pending',len(P.pending))
        elif k=='free': P.free(name)
        elif k=='dfree': P.dfree(name,info['ready'])
