# Simplified model of PyTorch 2.2 CUDACachingAllocator for a single stream (the offload copy stream).
kMinBlockSize=512; kSmallSize=1048576; kSmallBuffer=2097152; kLargeBuffer=20971520; kMinLargeAlloc=10485760; kRoundLarge=2097152
def round_size(s):
    if s<kMinBlockSize: return kMinBlockSize
    return kMinBlockSize*((s+kMinBlockSize-1)//kMinBlockSize)
def alloc_size(s):
    if s<=kSmallSize: return kSmallBuffer
    if s<kMinLargeAlloc: return kLargeBuffer
    return kRoundLarge*((s+kRoundLarge-1)//kRoundLarge)
class Block:
    __slots__=('seg','addr','size','alloc','prev','next','small','tag')
    def __init__(s,seg,addr,size,small):
        s.seg=seg;s.addr=addr;s.size=size;s.alloc=False;s.prev=None;s.next=None;s.small=small;s.tag=None
class Allocator:
    def __init__(s):
        s.free=set(); s.nseg=0; s.base=0x10000000; s.ties=[]
    def malloc(s,nbytes,tag=None):
        rs=round_size(nbytes); small = rs<=kSmallSize
        cands=[b for b in s.free if b.small==small and b.size>=rs]
        if cands:
            best=min(cands,key=lambda b:(b.size,b.addr))
            same=[b for b in cands if b.size==best.size and b.seg!=best.seg]
            if same: s.ties.append((tag,best.size,[b.seg for b in same],best.seg))
            s.free.discard(best); b=best
        else:
            sz=alloc_size(rs)
            b=Block(s.nseg,s.base,sz,small); s.nseg+=1; s.base+=sz+0x1000000
        rem=b.size-rs
        split = (rem>=kMinBlockSize) if small else (rem>kSmallSize)
        if split:
            r=Block(b.seg,b.addr+rs,rem,small)
            r.prev=b; r.next=b.next
            if b.next: b.next.prev=r
            b.next=r; b.size=rs
            s.free.add(r)
        b.alloc=True; b.tag=tag
        return b
    def freeb(s,b):
        b.alloc=False; b.tag=None
        # merge with prev/next
        for nb in (b.prev,b.next):
            pass
        p=b.prev
        if p and not p.alloc:
            s.free.discard(p)
            p.size+=b.size; p.next=b.next
            if b.next: b.next.prev=p
            b=p
        n=b.next
        if n and not n.alloc:
            s.free.discard(n)
            b.size+=n.size; b.next=n.next
            if n.next: n.next.prev=b
        s.free.add(b)
