from model import *
import functools, json, sys
RANK={'intact':0,'unknown':1,'corrupted':2}
def rel(x,y,tie):
    # relation of op x to op y: 'before','after','overlap'
    xs,xe,ys,ye=x['t_start_us'],x['t_end_us'],y['t_start_us'],y['t_end_us']
    if tie=='strict':
        if xe<ys: return 'before'
        if xs>ye: return 'after'
    else:
        if xe<=ys: return 'before'
        if xs>=ye: return 'after'
    return 'overlap'
@functools.lru_cache(None)
def B(r,k): return build(r,k)
def ov(a,b,c,d): return max(a,c)<min(b,d)
def cuts(a,b,regs):
    pts={a,b}
    for c,d in regs:
        if a<c<b: pts.add(c)
        if a<d<b: pts.add(d)
    pts=sorted(pts); return list(zip(pts[:-1],pts[1:]))
def handed(r,k,n,shares,tie='strict',why=None):
    F,H=B(r,k); j=bidx(n); hP,oP,nP,_=H[n]; a,b=oP,oP+nP
    f=F[j]; FR=f['C'] if f['multi'] else f['A']
    srcs=[]  # (lo,hi,status,reason)
    if j+1<9 and shares(j,j+1):
        for q in buckets[j+1]:
            hq,oq,nq,_=H[q]
            if ov(a,b,oq,oq+nq):
                rl=rel(hq,FR,tie)
                st={'before':'corrupted','overlap':'unknown','after':'intact'}[rl]
                srcs.append((max(a,oq),min(b,oq+nq),st,f'hook {q} {rl} final-read'))
    if j-1>=0 and shares(j-1,j):
        g=F[j-1]
        W=[('div',g['D'],0,g['N'])]
        if not g['multi']: W.append(('allreduce',g['A'],0,g['N']))
        for (dst,s0,m),op in g['CB']: W.append(('copyback',op,s0,s0+m))
        for nm,op,lo,hi in W:
            if ov(a,b,lo,hi):
                rl=rel(op,hP,tie)
                st={'after':'corrupted','overlap':'unknown','before':'intact'}[rl]
                srcs.append((max(a,lo),min(b,hi),st,f'prev-flush {nm} {rl} own hook'))
    res=[]
    for lo,hi in cuts(a,b,[(s[0],s[1]) for s in srcs]):
        st='intact';rs=[]
        for s in srcs:
            if s[0]<=lo and hi<=s[1]:
                if RANK[s[2]]>RANK[st]: st=s[2]
                if s[2]!='intact': rs.append(s[3])
        res.append((lo,hi,st,rs))
    return res
def summarize(res,mp=None):
    w=max(RANK[x[2]] for x in res)
    s=[k for k,v in RANK.items() if v==w][0]
    if mp: s=mp[s]
    return s
def applied(k,n,shares,tie='strict'):
    j=bidx(n); oP=boff(n); a,b=oP,oP+numel[n]
    # element owners
    parts=[]
    for r in range(4):
        s=max(off[n],r*PS); e=min(off[n]+numel[n],(r+1)*PS)
        if s<e: parts.append((r,oP+s-off[n],oP+e-off[n]))
    srcs=[]
    for r in range(4):
        for lo,hi,st,rs in handed(r,k,n,shares,tie):
            srcs.append((lo,hi,{'intact':'correct','unknown':'unknown','corrupted':'wrong'}[st],[f'r{r}:'+x for x in rs]))
    for o,lo0,hi0 in parts:
        F,H=B(o,k); f=F[j]
        K=f['K'][n]
        if f['multi']:
            RW=[op for (dst,s0,m),op in f['CB'] if s0<=lo0 and hi0<=s0+m]
            assert len(RW)==1; RW=RW[0]
        else: RW=f['A']
        if j+1<9 and shares(j,j+1):
            for q in buckets[j+1]:
                hq,oq,nq,_=H[q]
                if ov(lo0,hi0,oq,oq+nq):
                    r1=rel(hq,RW,tie); r2=rel(hq,K,tie)
                    if r1=='before': st='correct'
                    elif r1=='overlap' or r2=='overlap': st='unknown'
                    elif r2=='before': st='wrong'
                    else: st='correct'
                    srcs.append((max(lo0,oq),min(hi0,oq+nq),st,[f'owner r{o}: hook {q} vs resultwrite {r1}, vs keep {r2}']))
    R2={'correct':0,'unknown':1,'wrong':2}
    res=[]
    for lo,hi in cuts(a,b,[(s[0],s[1]) for s in srcs]):
        st='correct';rs=[]
        for s in srcs:
            if s[0]<=lo and hi<=s[1]:
                if R2[s[2]]>R2[st]: st=s[2]
                if s[2]!='correct': rs+=s[3]
        res.append((lo,hi,st,rs))
    w=max(R2[x[2]] for x in res)
    return [kk for kk,v in R2.items() if v==w][0],res
def modelA(j1,j2): return j1>=1 and j2>=1      # buf_0 (bucket index 0) protected
def modelNoBuf0(j1,j2): return True
if __name__=='__main__':
    shares={'A':modelA,'nobuf0':modelNoBuf0}[sys.argv[1] if len(sys.argv)>1 else 'A']
    Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/questions.json'))
    for q in Q['handed_over']:
        r,k,n=q['rank'],q['step'],q['tensor']
        if k<2: print(q,'not_recorded');continue
        res=handed(r,k,n,shares)
        print(q, summarize(res)); 
        for x in res: print('     ',x)
    for q in Q['applied']:
        k,n=q['step'],q['tensor']
        if k<2: print(q,'not_recorded');continue
        s,res=applied(k,n,shares)
        print(q,s)
        for x in res: print('     ',x[:3], x[3][:6])
