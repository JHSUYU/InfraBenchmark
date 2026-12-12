import sys, itertools; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim2 import Pool2, events, MiB
from alloc_sim import Blk
from events import FB
D=6262080
realA=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
class Pool3(Pool2):
    def __init__(s,init,override):
        super().__init__(init); s.override=override; s.close=[]; s.cur=None
    def process(s,t):
        # each pending block: ready if ready<=t (or overridden); FIFO stop at first not ready
        while s.pending:
            b=s.pending[0]
            key=(s.cur,b.nm)
            rdy=b.ready<=t
            if abs(t-b.ready)<THR: s.close.append(key)
            if key in s.override: rdy=not rdy
            if not rdy: break
            s.pending.pop(0); s._free(b)
    def dfree(s,name,ready):
        b=s.byname[name]; super().dfree(name,ready); b.nm=name.split('#')[0]
THR=1500
def sim(r, override=frozenset(), upto=None):
    L,ev=events(r)
    P=Pool3(realA,override)
    allocs=[]; bugs=[]
    for t,k,name,size,info in ev:
        if upto is not None and t>upto: break
        if k=='alloc':
            P.cur=name.split('#')[0]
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
    return res, P.close
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
if __name__=='__main__':
    for r,s,p in Q:
        base,close=sim(r)
        # close calls in the same step (names contain _s{s})
        cc=[c for c in close if f'_s{s}' in c[0]]
        cc=list(dict.fromkeys(cc))
        from collections import Counter
        outs=Counter()
        if len(cc)<=12:
            for k in range(len(cc)+1):
                for comb in itertools.combinations(cc,k):
                    res,_=sim(r,frozenset(comb))
                    outs[res[(s,p)]]+=1
        print(f'r{r} s{s} {p}: base={base[(s,p)]} closecalls={len(cc)} outcomes={dict(outs)}')
