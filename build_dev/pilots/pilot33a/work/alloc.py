KSMALL=1048576
class Block:
    __slots__=('seg','addr','size','state','name','comp')
    def __init__(s,seg,addr,size,state='free',name=None):
        s.seg=seg;s.addr=addr;s.size=size;s.state=state;s.name=name;s.comp=None
    def __repr__(s): return f'<{s.name}:{s.state}@{s.addr:#x}+{s.size}>'
class Pool:
    def __init__(s):
        s.segs={}   # segname -> list of blocks sorted by addr
        s.pending=[]
    def add_segment(s,name,base,size,allocs=()):
        bl=[]; a=base
        for (nm,sz) in allocs:
            if nm is None: bl.append(Block(name,a,sz,'free'))
            else: bl.append(Block(name,a,sz,'alloc',nm))
            a+=sz
        if a<base+size: bl.append(Block(name,a,base+size-a,'free'))
        s.segs[name]=bl
    def process(s,t):
        keep=[]
        for b in s.pending:
            if b.comp<=t: s._free(b)
            else: keep.append(b)
        s.pending=keep
    def _free(s,b):
        b.state='free'; b.name=None
        bl=s.segs[b.seg]; i=bl.index(b)
        # merge next
        if i+1<len(bl) and bl[i+1].state=='free':
            n=bl.pop(i+1); b.size+=n.size
        if i>0 and bl[i-1].state=='free':
            p=bl[i-1]; p.size+=b.size; bl.pop(i); b=p
        return b
    def malloc(s,t,size,name):
        s.process(t)
        best=None
        for bl in s.segs.values():
            for b in bl:
                if b.state=='free' and b.size>=size:
                    if best is None or (b.size,b.addr)<(best.size,best.addr): best=b
        if best is None: raise Exception('OOM need new segment')
        bl=s.segs[best.seg]; i=bl.index(best)
        if best.size-size>KSMALL:
            rem=Block(best.seg,best.addr+size,best.size-size,'free')
            best.size=size; bl.insert(i+1,rem)
        best.state='alloc'; best.name=name
        return best
    def free(s,b): return s._free(b)
    def dfree(s,b,comp):
        b.state='pending'; b.comp=comp; s.pending.append(b)
    def flush_all(s):
        for b in s.pending: s._free(b)
        s.pending=[]
    def dump(s):
        for nm,bl in s.segs.items(): print(nm,bl)
