import sys, bisect
sys.path.insert(0,'.')
SEG=20971520; SMALL=1048576
class Blk:
    __slots__=('ptr','size','alloc','pending','name','prev','next','complete','seg')
    def __init__(s,ptr,size,seg):
        s.ptr=ptr; s.size=size; s.alloc=False; s.pending=False; s.name=None; s.prev=None; s.next=None; s.complete=None; s.seg=seg
class Pool:
    def __init__(s, addr_dir=1):
        s.fl=[]  # sorted list of (size,ptr,blk)
        s.segs=[]; s.next_addr=1<<30; s.addr_dir=addr_dir
        s.byname={}; s.pend=[]  # list of blocks pending in FIFO
        s.log=[]
    def _ins(s,b): bisect.insort(s.fl,(b.size,b.ptr,id(b),b))
    def _rem(s,b):
        i=bisect.bisect_left(s.fl,(b.size,b.ptr,id(b),b))
        assert s.fl[i][3] is b; s.fl.pop(i)
    def new_segment(s,size=SEG):
        if s.addr_dir>0:
            ptr=s.next_addr; s.next_addr+=size+(1<<21)
        else:
            s.next_addr-=size+(1<<21); ptr=s.next_addr
        b=Blk(ptr,size,len(s.segs)); s.segs.append(b); return b
    def process(s,t):
        keep=[]
        for b in s.pend:
            if b.complete<=t:
                b.pending=False; s._free_block(b)
            else: keep.append(b)
        s.pend=keep
    def malloc(s,name,size,t):
        size=((size+511)//512)*512
        s.process(t)
        # find smallest free >= size
        i=bisect.bisect_left(s.free,(size,-1,-1,None)) if False else None
        cand=None
        for (sz,p,_,b) in s.fl:
            if sz>=size: cand=b; break
        if cand is None:
            cand=s.new_segment(SEG if size<10485760 else ((size+2097151)//2097152)*2097152)
        else:
            s._rem(cand)
        b=cand
        if b.size-size>SMALL:
            rem=Blk(b.ptr+size,b.size-size,b.seg)
            rem.prev=b; rem.next=b.next
            if b.next: b.next.prev=rem
            b.next=rem; b.size=size
            s._ins(rem)
        b.alloc=True; b.name=name
        s.byname[name]=b
        s.log.append(('alloc',name,b.ptr,b.size,t))
        return b
    def _free_block(s,b):
        b.alloc=False
        for nb in (b.prev,b.next):
            if nb is not None and (not nb.alloc) and (not nb.pending) and nb is not b:
                # merge nb into b
                s._rem(nb)
                if nb is b.prev:
                    b.ptr=nb.ptr; b.size+=nb.size; b.prev=nb.prev
                    if nb.prev: nb.prev.next=b
                else:
                    b.size+=nb.size; b.next=nb.next
                    if nb.next: nb.next.prev=b
        b.name=None
        s._ins(b)
    def free(s,name,t):
        s.process(t)
        b=s.byname.pop(name)
        s.log.append(('free',name,b.ptr,b.size,t))
        s._free_block(b)
    def free_pending(s,name,t,complete):
        s.process(t)
        b=s.byname.pop(name)
        s.log.append(('freep',name,b.ptr,b.size,t))
        b.alloc=False; b.pending=True; b.complete=complete
        s.pend.append(b)
