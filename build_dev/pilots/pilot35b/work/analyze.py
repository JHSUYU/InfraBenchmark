import sys, json
from sim import run
from names import names
N=names()
WRITER_KINDS=('M:','G:','I:','Tm','Te','Ta','Tc','O')
def analyze(r, preset=None):
    recs,ev,allocs,gpos,A=run(r,preset)
    from parse import pushes
    P=pushes(recs)
    res={}
    # free time of each G
    gfree={args[0]:t for t,k,args in ev if k=='free' and args[0].startswith('G:')}
    for g,(seg,off,size,tal) in gpos.items():
        _,st,n=g.split(':',2)
        st=int(st); k=N.index(n)
        i,nxt=P[r][st*82+k] if False else (None,None)
        tf=gfree[g]
        # find C
        i,nxt=pushes_cache[r][st*82+k]
        C=recs[nxt]
        # subsequent allocations overlapping [off,off+size) in same seg after tf
        hits=[]
        covered=[]
        for (t,name,sg,of,sz,idx) in allocs:
            if t<=tf or sg!=seg: continue
            if of<off+size and of+sz>off:
                hits.append((t,name,of,sz,idx))
        # determine verdict: walk hits in order; F's protect their range until after C
        verdict='correct'; detail=[]
        for (t,name,of,sz,idx) in hits:
            if name.startswith('F'):
                detail.append((name,'F-safe'))
                continue
            W=recs[idx]
            if W['t_end_us']<=C['t_start_us']: rel='BEFORE'
            elif W['t_start_us']>=C['t_end_us']: rel='after'
            else: rel='OVERLAP'
            detail.append((name,rel,W['seq']))
            if rel=='after': break
        # simplistic: wrong if any writer BEFORE before an 'after'
        rels=[d[1] for d in detail]
        if 'BEFORE' in rels: verdict='wrong'
        elif 'OVERLAP' in rels: verdict='unknown'
        res[(st,n)]=(verdict,detail[:4])
    return res
from parse import load
pushes_cache={}
if __name__=='__main__':
    from parse import pushes as _p
    for r in range(4):
        pushes_cache[r]=_p(load(r))
    out={}
    for r in range(4):
        res=analyze(r)
        out[r]=res
        for (st,n),(v,d) in sorted(res.items()):
            print(r,st,n,v,d)
