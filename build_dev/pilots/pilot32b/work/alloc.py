import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
from events import extract
DETAIL=False
NEWSEG='inc'
SEG=20*1024*1024; MB=1024*1024
def r512(s): return ((s+511)//512)*512
class Blk:
    __slots__=('addr','size','seg','alloc','pending','name','prev','next')
    def __init__(s,addr,size,seg):
        s.addr=addr;s.size=size;s.seg=seg;s.alloc=False;s.pending=False;s.name=None;s.prev=None;s.next=None
class Pool:
    def __init__(s): s.blocks=[]; s.nseg=0; s.base=10**10; s.low=10**10; s.ninit=None
    def new_seg(s,size=SEG):
        if s.ninit is not None and NEWSEG=='dec':
            s.low-=size*2; b=Blk(s.low,size,s.nseg)
        else:
            b=Blk(s.base,size,s.nseg); s.base+=size*2
        s.nseg+=1; s.blocks.append(b); return b
    def free_blocks(s): return [b for b in s.blocks if not b.alloc and not b.pending]
    def alloc(s,size,name):
        rs=r512(size)
        cands=[b for b in s.free_blocks() if b.size>=rs]
        if cands:
            b=min(cands,key=lambda b:(b.size,b.addr))
        else:
            b=s.new_seg(max(SEG,rs))
        if b.size-rs>MB:
            rem=Blk(b.addr+rs,b.size-rs,b.seg); rem.prev=b; rem.next=b.next
            if b.next: b.next.prev=rem
            b.next=rem; b.size=rs; s.blocks.append(rem)
        b.alloc=True; b.name=name
        return b
    def free(s,b):
        b.alloc=False; b.pending=False; b.name=None
        # merge
        if b.prev and not b.prev.alloc and not b.prev.pending:
            p=b.prev; p.size+=b.size; p.next=b.next
            if b.next: b.next.prev=p
            s.blocks.remove(b); b=p
        if b.next and not b.next.alloc and not b.next.pending:
            n=b.next; b.size+=n.size; b.next=n.next
            if n.next: n.next.prev=b
            s.blocks.remove(n)
        return b
def run(r,init,verbose=False):
    acts,copies=extract(r)
    pool=Pool()
    live={}
    # init: list of ('free',size) or ('alloc',size,name) placed consecutively in segments
    for seg in init:
        s=pool.new_seg(sum(x[1] for x in seg))
        cur=s
        for item in seg:
            kind,size=item[0],item[1]
            if cur.size>size:
                rem=Blk(cur.addr+size,cur.size-size,cur.seg); rem.prev=cur; rem.next=cur.next
                if cur.next: cur.next.prev=rem
                cur.next=rem; cur.size=size; pool.blocks.append(rem)
                nxt=rem
            else: nxt=None
            if kind=='alloc': cur.alloc=True; cur.name=item[2]; live[item[2]]=cur
            cur=nxt
    pool.ninit=pool.nseg
    bucket='N0'
    pending=[]  # (comp, blk)
    history={}  # name -> (addr,size,write_interval)
    writes=[]   # (addr,size,start,end,name)
    for (t,kind,name,size,extra) in acts:
        # process completed deferred frees
        done=[p for p in pending if p[0]<=t]
        for p in done:
            pending.remove(p); pool.free(p[1])
        if kind=='alloc':
            b=pool.alloc(size,name)
            if name.split(':')[-1].startswith('N@'):
                old=bucket; bucket=name; live[name]=b
            else:
                live[name]=b
                if extra: writes.append((b.addr,size,extra[0],extra[1],name,t))
        elif kind=='free':
            b=live.pop(name); history[name]=(b.addr,r512(1146880) if 'fc' in name else b.size,t)
            pool.free(b)
        elif kind=='dfree':
            nm = old if name=='BUCKET' else name
            b=live.pop(nm); b.pending=True; pending.append((extra,b))
            if name=='BUCKET': pass
    # harm analysis
    res={}
    for (k,nm),(cs,ce,csub) in copies.items():
        addr,size,tf=history[f'{k}:{nm}']
        verdict='correct'
        for (wa,ws,w0,w1,wn,wt) in writes:
            if wt>tf and wa<addr+size and addr<wa+ws and w0<ce:
                # writer allocated after free? ensure writer alloc happened after copy submit
                if DETAIL: print('   ',k,nm,'copy',cs,ce,'writer',wn,w0,w1, 'addr',addr,wa)
                if w1<cs: verdict='wrong'; break
                else: verdict='unknown'
        res[(k,nm)]=verdict
    return res
if __name__=='__main__':
    r=int(sys.argv[1])
    inits={
     'A':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')],[('free',SEG)]],
     'B':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')]],
     'C':[[('free',SEG)],[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')],[('free',SEG)]],
     'D':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',7303360+1146880,'gbuf')],[('alloc',1146880,'N0'),('free',SEG-1146880)]],
    }
    import collections
    for key,init in inits.items():
        res=run(r,init)
        c=collections.Counter(res.values())
        print(key,dict(c))
