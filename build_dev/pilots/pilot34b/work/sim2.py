# Address-level model of PyTorch's caching allocator (large pool, one stream) driven by trace events.
import pickle, sys
SEG=20971520; S=1146880; SMALL=1048576
allev=pickle.load(open('events3.pkl','rb'))
wres=pickle.load(open('weights.pkl','rb'))
class Alloc:
    def __init__(s, layout):
        s.blocks={}  # ptr -> [size, state, seg]
        s.segs=[]
        s.nextbase=10**9
        s.pending=[]  # (release_t, ptr)
        for seg in layout:
            base=s.nextbase; s.nextbase+=SEG*4
            p=base
            for size,state in seg:
                s.blocks[p]=[size,state,base]; p+=size
            assert p-base==SEG, (p-base)
    def _neighbors(s,ptr):
        size,st,seg=s.blocks[ptr]
        nxt=ptr+size if ptr+size in s.blocks and s.blocks[ptr+size][2]==seg else None
        prv=None
        for q,(sz,st2,sg) in s.blocks.items():
            if q+sz==ptr and sg==seg: prv=q; break
        return prv,nxt
    def _free(s,ptr):
        s.blocks[ptr][1]='free'
        prv,nxt=s._neighbors(ptr)
        if nxt is not None and s.blocks[nxt][1]=='free':
            s.blocks[ptr][0]+=s.blocks[nxt][0]; del s.blocks[nxt]
        if prv is not None and s.blocks[prv][1]=='free':
            s.blocks[prv][0]+=s.blocks[ptr][0]; del s.blocks[ptr]
    def process(s,t):
        keep=[]
        for rt,p in sorted(s.pending):
            if rt<=t: s._free(p)
            else: keep.append((rt,p))
        s.pending=keep
    def malloc(s,t,size):
        s.process(t)
        cands=[(b[0],p) for p,b in s.blocks.items() if b[1]=='free' and b[0]>=size]
        if not cands:
            base=s.nextbase; s.nextbase+=SEG*4
            s.blocks[base]=[SEG,'free',base]
            cands=[(SEG,base)]
        bsz,p=min(cands)
        if bsz-size>SMALL:
            s.blocks[p+size]=[bsz-size,'free',s.blocks[p][2]]
            s.blocks[p][0]=size
        s.blocks[p][1]='alloc'
        return p
    def free(s,ptr): s._free(ptr)
    def pfree(s,ptr,rt):
        s.blocks[ptr][1]='pending'; s.pending.append((rt,ptr))

def run(r, layout, b0_ptr_index):
    A=Alloc(layout)
    # initial buffer: the allocated block with index b0_ptr_index among 'B0' marked blocks
    buf=[p for p,b in sorted(A.blocks.items()) if b[1]=='B0'][0]
    A.blocks[buf][1]='alloc'
    for p,b in A.blocks.items():
        if b[1]=='fixed': b[1]='alloc'
    ids={}   # id -> (ptr,size,op)
    watch={} # key -> dict(lo,hi,hits=[])
    for e in allev[r]:
        kind=e[0]
        if kind=='alloc':
            _,t,bid,size,tag,op=e
            p=A.malloc(t,size)
            ids[bid]=(p,size,op,tag)
            for k,w in watch.items():
                if w['open'] and p<w['hi'] and p+size>w['lo']:
                    w['hits'].append((tag,op))
        elif kind=='free':
            bid=e[2]
            p,size,op,tag=ids[bid]
            A.free(p)
            if len(e)>3:
                key=e[3][1:]
                watch[key]=dict(lo=p,hi=p+S,hits=[],open=True,push=e[4])
        elif kind=='pfree':
            _,t,bid,rt=e
            A.pfree(ids[bid][0],rt)
        elif kind=='flush':
            _,t,used,done,op=e
            # close watches whose copy finished before now (host time) - later allocations are harmless
            for k,w in watch.items():
                if w['open'] and w['push']['t_end_us']<t: w['open']=False
            if used:
                p=A.malloc(t,S)
                for k,w in watch.items():
                    if w['open'] and p<w['hi'] and p+S>w['lo']:
                        w['hits'].append((('BUF',),None))
                A.pfree(buf,done); buf=p
    return watch
def verdict(w):
    push=w['push']; res='correct'; why=[]
    for tag,op in w['hits']:
        if tag[0]=='BUF': why.append('buf'); continue
        if op['t_end_us']<push['t_start_us']: res='wrong'; why.append(f"{tag[0]}{tag[1:]}<")
        elif op['t_start_us']>push['t_end_us']: why.append(f"{tag[0]}>")
        else:
            if res!='wrong': res='unknown'
            why.append(f"{tag[0]}x")
    return res,why
F='free'
layouts={
 'L1':[[(S,'B0'),(SEG-S,'fixed')],[(SEG,F)]],
 'L2':[[(S,'B0'),(SEG-S,F)]],
 'L3':[[(6262272,'fixed'),(S,'B0'),(SEG-6262272-S,F)]],
 'L4':[[(3*SMALL,F),(SMALL,'fixed'),(S,'B0'),(SEG-4*SMALL-S,F)]],
 'L5':[[(SEG-S,F),(S,'B0')],[(SEG,F)]],
 'L6':[[(12524544,'fixed'),(SEG-12524544-S,F),(S,'B0')]],
 'L7':[[(S,'B0'),(2*S,'fixed'),(SEG-3*S,F)]],
}
if __name__=='__main__':
    allres={}
    for name,lay in layouts.items():
        for r in range(4):
            w=run(r,lay,0)
            for k,v in w.items():
                allres.setdefault((r,)+k,{})[name]=verdict(v)
    pickle.dump(allres,open('sim2res.pkl','wb'))
    qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
    qs+= [(r,2,2,'fc1') for r in range(4)]+[(r,5,5,'fc1') for r in range(4)]+[(r,0,3,'fc1') for r in range(4)]+[(r,1,5,'fc2') for r in range(4)]+[(r,7,2,'fc1') for r in range(4)]
    for q in qs:
        print(q, ' '.join(f"{n}:{allres[q][n][0][:4]}({','.join(allres[q][n][1])})" for n in layouts))
