import sys, itertools; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
import flip
from flip import Pool3, events, FB, MiB
D=6262080
INITS={'A':[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]],
       'B':[[(20*MiB,'free',None)],[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]]}
XOP=1500; XF=1000
def sim(r, init, override=frozenset()):
    L,ev=events(r)
    P=Pool3(init,override)
    allocs=[]; bugs=[]; plaus=[]
    for t,k,name,size,info in ev:
        if k=='alloc':
            nm=name.split('#')[0]
            for b in P.pending:
                mg=t-b.ready
                isF=nm.startswith('F_')
                if (not isF and 0<mg<XOP) or (isF and -XF<mg<0): plaus.append((nm,b.nm,int(mg)))
            P.cur=nm
            rg=P.malloc(name,size,t); allocs.append((t,name,rg,info))
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free':
            b=P.byname[name]; rg=(b.addr,b.addr+FB)
            if info.get('bug'): bugs.append((t,name,rg,info))
            P.free(name)
        elif k=='dfree': P.dfree(name,info['ready'])
    res={}
    for tf,name,rg,info in bugs:
        rd=info['reader']; verdict='correct'
        for t,n2,rg2,inf2 in allocs:
            if t<tf: continue
            if rg2[0]<rg[1] and rg[0]<rg2[1]:
                w=inf2.get('writer')
                if w is None: continue
                if w['t_start_us']>rd['t_end_us']: break
                if w['t_end_us']<rd['t_start_us']: verdict='wrong'; break
                if verdict=='correct': verdict='unknown'
        res[(info['step'],info['param'])]=verdict
    return res, plaus
def robust(r,s,p,init):
    base,pl=sim(r,init)
    cc=[c[:2] for c in pl if f'_s{s}' in c[0]]
    cc=list(dict.fromkeys(cc))
    outs={}
    for k in range(len(cc)+1):
        for comb in itertools.combinations(cc,k):
            res,_=sim(r,init,frozenset(comb)); v=res[(s,p)]
            outs[v]=outs.get(v,0)+1
    return base[(s,p)], len(cc), outs
if __name__=='__main__':
    Q=flip.Q
    A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
    for iname in INITS:
        print('== init',iname)
        for r,s,p in Q: print('  local',r,s,p,robust(r,s,p,INITS[iname]))
        for s,p in A:
            print('  applied',s,p,[robust(r,s,p,INITS[iname]) for r in range(4)])
