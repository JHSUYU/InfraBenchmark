import bisect
KSMALL=1048576
class Block:
    __slots__=('addr','size','alloc','seg','tag','pending')
    def __init__(s,addr,size,seg):
        s.addr=addr;s.size=size;s.alloc=False;s.seg=seg;s.tag=None;s.pending=False
class Allocator:
    def __init__(s, verbose=False):
        s.segs=[]   # list of lists of blocks ordered by addr
        s.pending=[]  # (completion, block)
        s.bytag={}
        s.next_seg_addr=10**9
        s.log=[]
        s.verbose=verbose
    def add_segment(s, addr, size):
        seg=[Block(addr,size,None)]
        seg[0].seg=seg
        s.segs.append(seg)
        return seg
    def place(s, seg, addr, size, tag):
        """mark [addr,addr+size) inside a free block of seg as allocated with tag (for initial layout)"""
        for i,b in enumerate(seg):
            if not b.alloc and b.addr<=addr and addr+size<=b.addr+b.size:
                parts=[]
                if addr>b.addr: parts.append(Block(b.addr,addr-b.addr,seg))
                nb=Block(addr,size,seg); nb.alloc=True; nb.tag=tag; parts.append(nb)
                if addr+size<b.addr+b.size: parts.append(Block(addr+size,b.addr+b.size-addr-size,seg))
                seg[i:i+1]=parts
                s.bytag[tag]=nb
                return nb
        raise Exception('cannot place')
    def free_blocks(s):
        return [b for seg in s.segs for b in seg if not b.alloc and not b.pending]
    def process(s, t):
        keep=[]
        for comp,b in s.pending:
            if comp<=t:
                b.pending=False; b.alloc=False; tag=b.tag; b.tag=None
                s._merge(b)
            else: keep.append((comp,b))
        s.pending=keep
    def _merge(s,b):
        seg=b.seg; i=seg.index(b)
        # merge with next
        if i+1<len(seg) and not seg[i+1].alloc and not seg[i+1].pending:
            nb=seg[i+1]; b.size+=nb.size; del seg[i+1]
        if i-1>=0 and not seg[i-1].alloc and not seg[i-1].pending:
            pb=seg[i-1]; pb.size+=b.size; del seg[i]
    def malloc(s, size, tag, t):
        s.process(t)
        fb=[b for b in s.free_blocks() if b.size>=size]
        if not fb:
            segsize=20*1048576 if size<10*1048576 else ((size+2*1048576-1)//(2*1048576))*2*1048576
            seg=s.add_segment(s.next_seg_addr,segsize); s.next_seg_addr+=segsize+1048576
            fb=[seg[0]]
            s.log.append(('newseg',t,tag))
        b=min(fb,key=lambda b:(b.size,b.addr))
        seg=b.seg
        if b.size-size>KSMALL:
            i=seg.index(b)
            rem=Block(b.addr+size,b.size-size,seg)
            b.size=size
            seg.insert(i+1,rem)
        b.alloc=True; b.tag=tag
        s.bytag[tag]=b
        if s.verbose: print(f'{t:14.1f} malloc {tag:40s} -> {b.addr:12d} ({b.size})')
        return b
    def free(s, tag, t, completion=None):
        b=s.bytag.pop(tag)
        if completion is not None and completion>t:
            b.pending=True
            s.pending.append((completion,b))
        else:
            b.alloc=False; b.tag=None
            s._merge(b)
        if s.verbose: print(f'{t:14.1f} free   {tag:40s}    {b.addr:12d} {"(deferred until %.1f)"%completion if completion else ""}')
