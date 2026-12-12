import sys
from events import build, S, O
from alloc import Allocator, SEG
_cache={}
def run(r, preset=None, verbose=False):
    if r not in _cache: _cache[r]=build(r)
    recs,ev=_cache[r]
    A=Allocator()
    if preset is None:
        A.malloc('F0',S,-1)
    else:
        preset(A)
    gpos={}
    allocs=[]
    for t,kind,args in ev:
        if kind=='alloc':
            name,size,idx,st=args
            b=A.malloc(name,size,t)
            allocs.append((t,name,b.seg,b.off,size,idx))
            if name.startswith('G:'): gpos[name]=(b.seg,b.off,size,t)
        elif kind=='free':
            if args[0] in A.byname: A.free(args[0],t)
            else: print('missing free',args, file=sys.stderr)
        elif kind=='pfree':
            A.pfree(args[0],args[1])
    return recs,ev,allocs,gpos,A
