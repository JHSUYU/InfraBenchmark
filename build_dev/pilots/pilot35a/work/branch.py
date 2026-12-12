import sys, copy, functools; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim import Blk, MiB
from events import build, FB
D=6262080
INITS={'A':[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]],
       'B':[[(20*MiB,'free',None)],[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')]]}
class P:
    def __init__(s,init):
        s.segs=[]; s.byname={}; s.pending=[]; s.hi=0
        for spec in init:
            seg=[]; s.segs.append(seg); a=s.hi; s.hi+=1<<32
            for size,state,name in spec:
                b=Blk(seg,a,size,state,name); seg.append(b); a+=size
                if name: s.byname[name]=b
    def _free(s,b):
        b.state='free'; b.name=None
        seg=b.seg; i=seg.index(b)
        if i+1<len(seg) and seg[i+1].state=='free':
            n=seg.pop(i+1); b.size+=n.size
        if i>0 and seg[i-1].state=='free':
            p=seg[i-1]; p.size+=b.size; seg.pop(i)
    def malloc(s,name,size,win,t,decide):
        # process events: FIFO; readiness decided by window
        while s.pending:
            b=s.pending[0]
            if b.ready<=win[0]: rdy=True
            elif b.ready>win[1]: rdy=False
            else: rdy=decide(b.ready<=t)
            if not rdy: break
            s.pending.pop(0); s._free(b)
        best=None
        for seg in s.segs:
            for b in seg:
                if b.state=='free' and b.size>=size:
                    if best is None or (b.size,b.addr)<(best.size,best.addr): best=b
        if best is None:
            seg=[]; s.segs.append(seg); a=s.hi; s.hi+=1<<32
            best=Blk(seg,a,20*MiB if size<10*MiB else ((size+2*MiB-1)//(2*MiB))*2*MiB,'free'); seg.append(best)
        seg=best.seg; i=seg.index(best)
        if best.size-size>MiB:
            rem=Blk(seg,best.addr+size,best.size-size,'free'); seg.insert(i+1,rem); best.size=size
        best.state='alloc'; best.name=name; s.byname[name]=best
        return (best.addr,best.addr+size)
    def free(s,name): s._free(s.byname.pop(name))
    def dfree(s,name,ready):
        b=s.byname.pop(name); b.state='pending'; b.ready=ready; s.pending.append(b)

@functools.lru_cache(None)
def ev_of(r): return build(r)

def step_bounds(ev):
    starts=[i for i,e in enumerate(ev) if e[1]=='alloc' and '_buf0' in e[2]]
    return starts+[len(ev)]

def run_events(pool, evs, choices):
    taken=[]; allocs=[]; bugs=[]
    def decide(default):
        k=len(taken)
        v=choices[k] if k<len(choices) else default
        taken.append(v); return v
    for t,k,name,size,info in evs:
        if k=='alloc':
            rg=pool.malloc(name,size,info.get('win',(t,t)),t,decide); allocs.append((t,name,rg,info))
            if name.startswith('F_s0_buf0') and 'F_init' in pool.byname: pool.free('F_init')
        elif k=='free':
            b=pool.byname[name]; rg=(b.addr,b.addr+FB)
            if info.get('bug'): bugs.append((t,name,rg,info))
            pool.free(name)
        elif k=='dfree': pool.dfree(name,info['ready'])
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
    return res, taken

def explore_step(r, s, init='A', limit=200000):
    L,ev=ev_of(r)
    b=step_bounds(ev)
    # default-run up to step start
    pool=P(INITS[init])
    run_events(pool, ev[:b[s]], [])
    start=copy.deepcopy(pool)
    evs=ev[b[s]:b[s+1]]
    outcomes={}   # key -> set of verdicts
    nleaves=[0]
    def explore(prefix):
        pool=copy.deepcopy(start)
        res,taken=run_events(pool, evs, prefix)
        nleaves[0]+=1
        for k,v in res.items(): outcomes.setdefault(k,set()).add(v)
        if nleaves[0]>limit: return
        for j in range(len(prefix), len(taken)):
            explore(taken[:j]+[not taken[j]])
    explore([])
    return outcomes, nleaves[0]
if __name__=='__main__':
    r,s=int(sys.argv[1]),int(sys.argv[2]); init=sys.argv[3] if len(sys.argv)>3 else 'A'
    out,n=explore_step(r,s,init)
    print('leaves',n)
    for k in sorted(out): print(k,sorted(out[k]))
