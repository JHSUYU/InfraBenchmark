import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim2 import Pool2, events, MiB
from events import FB
D=6262080
realA=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
for r in range(4):
    L,ev=events(r)
    P=Pool2(realA)
    close=[]
    for t,k,name,size,info in ev:
        if k=='alloc':
            for b in P.pending:
                mg=t-b.ready
                if abs(mg)<1000: close.append((int(t),name.split('#')[0],b.name.split('#')[0] if b.name else '?',int(mg)))
            P.malloc(name,size,t)
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free': P.free(name)
        elif k=='dfree':
            b=P.byname[name]; P.dfree(name,info['ready']); b.name=name
    print('rank',r,len(close))
    for c in close: print('   ',c)
