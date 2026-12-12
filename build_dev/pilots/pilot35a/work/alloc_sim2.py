import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim import Blk, MiB
from events import build, FB
import functools
class Pool2:
    def __init__(s, init_segments, newseg_low=False, ready_delay=0.0):
        s.segs=[]; s.byname={}; s.pending=[]; s.hi=0; s.lo=0; s.newseg_low=newseg_low; s.ready_delay=ready_delay
        for spec in init_segments: s._newseg(sum(x[0] for x in spec), spec, init=True)
    def _newseg(s,total,spec=None,init=False):
        if s.newseg_low and not init:
            s.lo-= 1<<32; base=s.lo
        else:
            base=s.hi; s.hi+= 1<<32
        seg=[]; s.segs.append(seg); a=base
        for size,state,name in (spec or [(total,'free',None)]):
            b=Blk(seg,a,size,state,name); seg.append(b); a+=size
            if name: s.byname[name]=b
        return seg
    def process(s,t):
        while s.pending and s.pending[0].ready+s.ready_delay<=t:
            b=s.pending.pop(0); s._free(b)
    def _free(s,b):
        b.state='free'; b.name=None
        seg=b.seg; i=seg.index(b)
        if i+1<len(seg) and seg[i+1].state=='free':
            n=seg.pop(i+1); b.size+=n.size
        if i>0 and seg[i-1].state=='free':
            p=seg[i-1]; p.size+=b.size; seg.pop(i)
    def malloc(s,name,size,t):
        s.process(t)
        best=None
        for seg in s.segs:
            for b in seg:
                if b.state=='free' and b.size>=size:
                    if best is None or (b.size,b.addr)<(best.size,best.addr): best=b
        if best is None:
            tot=20*MiB if size<10*MiB else ((size+2*MiB-1)//(2*MiB))*2*MiB
            seg=s._newseg(tot); best=seg[0]
        seg=best.seg; i=seg.index(best)
        if best.size-size>MiB:
            rem=Blk(seg,best.addr+size,best.size-size,'free'); seg.insert(i+1,rem); best.size=size
        best.state='alloc'; best.name=name; s.byname[name]=best
        return (best.addr,best.addr+size)
    def free(s,name):
        b=s.byname.pop(name); s._free(b)
    def dfree(s,name,ready):
        b=s.byname.pop(name); b.state='pending'; b.ready=ready; s.pending.append(b)

@functools.lru_cache(None)
def events(r):
    return build(r)

def run2(r, init, newseg_low=False, ready_delay=0.0, m_early=False):
    L,ev=events(r)
    ev=list(ev)
    if m_early:
        # free M right after G is freed (before the flush allocates a new buffer)
        gfree={}
        for e in ev:
            if e[1]=='free' and e[4].get('bug'): gfree[e[2].split('#')[0].replace('G_','')]=e[0]
        ev2=[]
        for e in ev:
            if e[1]=='free' and e[2].startswith('M_'):
                key=e[2].split('#')[0].replace('M_','')
                e=(gfree[key]+0.01,)+e[1:]
            ev2.append(e)
        ev=sorted(ev2,key=lambda e:e[0])
    P=Pool2(init,newseg_low,ready_delay)
    allocs=[]; bugs=[]
    for t,k,name,size,info in ev:
        if k=='alloc':
            rg=P.malloc(name,size,t); allocs.append((t,name,rg,info))
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free':
            b=P.byname[name]; rg=(b.addr,b.addr+FB)
            if info.get('bug'): bugs.append((t,name,rg,info))
            P.free(name)
        elif k=='dfree':
            P.dfree(name,info['ready'])
    res={}
    for tf,name,rg,info in bugs:
        rd=info['reader']; verdict='correct'; hits=[]
        for t,n2,rg2,inf2 in allocs:
            if t<tf: continue
            if rg2[0]<rg[1] and rg[0]<rg2[1]:
                w=inf2.get('writer')
                if w is None: hits.append((n2,'F')); continue
                if w['t_start_us']>rd['t_end_us']: hits.append((n2,'after')); break
                if w['t_end_us']<rd['t_start_us']:
                    hits.append((n2,'BEFORE')); verdict='wrong'; break
                hits.append((n2,'OVERLAP'))
                if verdict=='correct': verdict='unknown'
        res[(info['step'],info['param'])]=(verdict,hits[:3])
    return res
