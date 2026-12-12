import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from events import build, FB
MiB=1<<20
class Blk:
    __slots__=('seg','addr','size','state','name','ready','nm')
    def __init__(s,seg,addr,size,state='free',name=None):
        s.seg=seg; s.addr=addr; s.size=size; s.state=state; s.name=name; s.ready=None
class Pool:
    def __init__(s, init_segments):
        # init_segments: list of lists of (size, state, name)
        s.segs=[]; s.byname={}; s.pending=[]; s.nextbase=0
        for spec in init_segments:
            s._newseg(sum(x[0] for x in spec), spec)
    def _newseg(s,total,spec=None):
        base=s.nextbase; s.nextbase+= 1<<32
        seg=[]; s.segs.append(seg); a=base
        for size,state,name in (spec or [(total,'free',None)]):
            b=Blk(seg,a,size,state,name); seg.append(b); a+=size
            if name: s.byname[name]=b
        return seg
    def process(s,t):
        while s.pending and s.pending[0].ready<=t:
            b=s.pending.pop(0); s._free(b)
    def _free(s,b):
        b.state='free'; b.name=None
        seg=b.seg; i=seg.index(b)
        # merge next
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
        return (best.addr,best.addr+best.size)
    def free(s,name):
        b=s.byname.pop(name); s._free(b)
    def dfree(s,name,ready):
        b=s.byname.pop(name); b.state='pending'; b.ready=ready; s.pending.append(b)

def run(r, init, verbose=False):
    L,ev=build(r)
    P=Pool(init)
    allocs=[]   # (t, name, range, info)
    bugs=[]     # (t_free, name, range, info)
    for t,k,name,size,info in ev:
        if name and name.startswith('F_s0_buf0'):
            # initial flat buffer (allocated before the loop) is released when buf_0 replaces it
            pass
        if k=='alloc':
            rg=P.malloc(name,size,t); allocs.append((t,name,rg,info))
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free':
            b=P.byname[name]; rg=(b.addr,b.addr+b.size)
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
                if w is None:   # flat buffer, written on the reduce stream after the read
                    hits.append((n2,'F')); continue
                if w['t_start_us']>rd['t_end_us']: hits.append((n2,'after')); break
                if w['t_end_us']<rd['t_start_us']:
                    hits.append((n2,'BEFORE')); verdict='wrong'; break
                hits.append((n2,'OVERLAP'))
                if verdict=='correct': verdict='unknown'
        res[(info['step'],info['param'])]=(verdict,hits[:3])
    return res
if __name__=='__main__':
    r=int(sys.argv[1])
    init=[[(3*6262080,'alloc','persist'),(FB,'alloc','F_init'),(20*MiB-3*6262080-FB,'free',None)]]
    res=run(r,init)
    for k,v in sorted(res.items()): print(k,v)
