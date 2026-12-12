# Model of PyTorch 2.2 CUDACachingAllocator for one stream (no record_stream, no expandable segments)
kMinBlockSize=512; kSmallSize=1<<20; kSmallBuffer=2<<20; kLargeBuffer=20<<20; kMinLargeAlloc=10<<20; kRoundLarge=2<<20
def round_size(s):
    if s<kMinBlockSize: return kMinBlockSize
    return kMinBlockSize*((s+kMinBlockSize-1)//kMinBlockSize)
def alloc_size(s):
    if s<=kSmallSize: return kSmallBuffer
    if s<kMinLargeAlloc: return kLargeBuffer
    return kRoundLarge*((s+kRoundLarge-1)//kRoundLarge)
class Block:
    __slots__=('ptr','size','alloc','seg','small','prev','next','tag')
    def __init__(s,ptr,size,seg,small):
        s.ptr=ptr;s.size=size;s.alloc=False;s.seg=seg;s.small=small;s.prev=None;s.next=None;s.tag=None
class Allocator:
    def __init__(self,seg_gap=1<<30):
        self.free=set(); self.nseg=0; self.next_addr=1<<40; self.seg_gap=seg_gap; self.ties=[]
        self.seg_order_sensitive=[]
    def malloc(self,nbytes,tag):
        size=round_size(nbytes); small=size<=kSmallSize
        cands=[b for b in self.free if b.small==small and b.size>=size]
        if cands:
            m=min(b.size for b in cands)
            same=[b for b in cands if b.size==m]
            if len(set(b.seg for b in same))>1: self.seg_order_sensitive.append((tag,[(b.seg,b.ptr,b.size) for b in same]))
            b=min(same,key=lambda b:b.ptr)
            self.free.remove(b)
        else:
            asz=alloc_size(size)
            b=Block(self.next_addr,asz,self.nseg,small); self.nseg+=1
            self.next_addr+=asz+self.seg_gap
        rem=b.size-size
        split = rem>=kMinBlockSize if small else rem>kSmallSize
        if split:
            r=Block(b.ptr+size,rem,b.seg,small)
            r.prev=b; r.next=b.next
            if b.next: b.next.prev=r
            b.next=r; b.size=size
            self.free.add(r)
        b.alloc=True; b.tag=tag
        return b
    def release(self,b):
        assert b.alloc
        b.alloc=False; b.tag=None
        p=b.prev
        if p is not None and not p.alloc:
            self.free.remove(p)
            p.size+=b.size; p.next=b.next
            if b.next: b.next.prev=p
            b=p
        n=b.next
        if n is not None and not n.alloc:
            self.free.remove(n)
            b.size+=n.size; b.next=n.next
            if n.next: n.next.prev=b
        self.free.add(b)
