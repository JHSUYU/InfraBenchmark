# Minimal model of PyTorch 2.2 CUDACachingAllocator for a single stream (stream 22 only)
kMinBlockSize=512; kSmallSize=1<<20; kSmallBuffer=2<<20; kLargeBuffer=20<<20; kMinLargeAlloc=10<<20; kRoundLarge=2<<20
def round_size(s):
    if s<kMinBlockSize: return kMinBlockSize
    return kMinBlockSize*((s+kMinBlockSize-1)//kMinBlockSize)
def alloc_size(s):
    if s<=kSmallSize: return kSmallBuffer
    if s<kMinLargeAlloc: return kLargeBuffer
    return kRoundLarge*((s+kRoundLarge-1)//kRoundLarge)
class Block:
    def __init__(s,ptr,size,small,seg):
        s.ptr=ptr;s.size=size;s.small=small;s.seg=seg;s.prev=None;s.next=None;s.allocated=False
    def is_split(s): return s.prev is not None or s.next is not None
class Alloc:
    def __init__(s,seg_order='increasing'):
        s.pools={True:set(),False:set()}
        s.next_addr=1<<40
        s.nseg=0
        s.seg_order=seg_order
        s.ties=[]
    def malloc(s,nbytes):
        size=round_size(nbytes)
        small=size<=kSmallSize
        pool=s.pools[small]
        cands=[b for b in pool if b.size>=size]
        blk=None
        if cands:
            ms=min(b.size for b in cands)
            same=[b for b in cands if b.size==ms]
            if len(set(b.seg for b in same))>1: s.ties.append((nbytes,[(b.seg,b.ptr,b.size) for b in same]))
            blk=min(same,key=lambda b:b.ptr)
            pool.remove(blk)
        else:
            asz=alloc_size(size)
            if s.seg_order=='increasing':
                ptr=s.next_addr; s.next_addr+=asz+(1<<30)
            else:
                ptr=s.next_addr; s.next_addr-=asz+(1<<30)
            blk=Block(ptr,asz,small,s.nseg); s.nseg+=1
        rem=blk.size-size
        split= rem>=kMinBlockSize if small else rem>kSmallSize
        if split:
            nb=Block(blk.ptr,size,small,blk.seg)
            nb.prev=blk.prev
            if nb.prev: nb.prev.next=nb
            nb.next=blk
            blk.prev=nb
            blk.ptr+=size; blk.size-=size
            pool.add(blk)
            blk=nb
        blk.allocated=True
        return blk
    def free(s,blk):
        blk.allocated=False
        pool=s.pools[blk.small]
        for c in (blk.prev,blk.next):
            if c is None or c.allocated: continue
            if blk.prev is c:
                blk.ptr=c.ptr; blk.prev=c.prev
                if blk.prev: blk.prev.next=blk
            else:
                blk.next=c.next
                if blk.next: blk.next.prev=blk
            blk.size+=c.size
            pool.remove(c)
        pool.add(blk)
