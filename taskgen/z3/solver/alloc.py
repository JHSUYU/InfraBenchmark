SEG=20*1024*1024
KSMALL=1024*1024
class Block:
    __slots__=("seg","off","size","alloc","name","pending","pname")
    def __init__(s,seg,off,size):
        s.seg=seg;s.off=off;s.size=size;s.alloc=False;s.name=None;s.pending=None;s.pname=None
class Allocator:
    def __init__(self, segbase_order=None, preset=None):
        self.segs=[]   # list of list of blocks sorted by off
        self.byname={}
        self.pending=[]
        self.log=[]
        if preset: preset(self)
    def new_segment(self,size=SEG):
        sid=len(self.segs)
        b=Block(sid,0,size)
        self.segs.append([b])
        return b
    def free_blocks(self):
        for seg in self.segs:
            for b in seg:
                if not b.alloc and b.pending is None: yield b
    def process(self,t):
        keep=[]
        for b in self.pending:
            if b.pending<=t:
                b.pending=None; self._free(b)
            else: keep.append(b)
        self.pending=keep
    def malloc(self,name,size,t):
        self.process(t)
        cands=[b for b in self.free_blocks() if b.size>=size]
        if cands:
            b=min(cands,key=lambda b:(b.size,b.seg,b.off))
        else:
            b=self.new_segment(max(SEG,size))
        seg=self.segs[b.seg]
        if b.size-size>KSMALL:
            nb=Block(b.seg,b.off+size,b.size-size)
            b.size=size
            seg.insert(seg.index(b)+1,nb)
        b.alloc=True;b.name=name
        self.byname[name]=b
        return b
    def _free(self,b):
        b.alloc=False; b.name=None
        seg=self.segs[b.seg]
        i=seg.index(b)
        # merge next
        if i+1<len(seg):
            n=seg[i+1]
            if not n.alloc and n.pending is None:
                b.size+=n.size; seg.pop(i+1)
        if i>0:
            p=seg[i-1]
            if not p.alloc and p.pending is None:
                p.size+=b.size; seg.pop(i)
    def free(self,name,t):
        b=self.byname.pop(name)
        self._free(b)
    def pfree(self,name,tc):
        b=self.byname.pop(name)
        b.pending=tc
        self.pending.append(b)
