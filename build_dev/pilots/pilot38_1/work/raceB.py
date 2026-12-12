from race import *
from hostwin import ht
import itertools
@functools.lru_cache(None)
def reuse_flags(r,k):
    S=steps(load(r)); bw,fl,hk,ev=analyze(S[k]); F,H=B(r,k)
    flags=[]
    for j in range(9):
        if j==0: flags.append('no'); continue
        if j==8: flags.append('no'); continue
        if F[j]['multi']: flags.append('yes'); continue
        f=fl[j]
        last=max([f['start']['t_us']]+[ht(d) for d in f['ops']])
        hs=hk[f['hooks_before']]['t_submit_us']
        ar=F[j]['A']['t_end_us']
        flags.append('yes' if ar<last else ('no' if ar>hs else 'amb'))
    return flags
def merge(sts,order):
    s=set(sts)
    if len(s)==1: return s.pop()
    return 'unknown'
def handedB(r,k,n,tie='strict'):
    j=bidx(n); fl=reuse_flags(r,k)
    rel_flags=[i for i in (j-1,j) if 0<=i<9]
    opts=[['yes','no'] if fl[i]=='amb' else [fl[i]] for i in rel_flags]
    outs=[]
    for combo in itertools.product(*opts):
        d=dict(zip(rel_flags,combo))
        sh=lambda a,b,d=d: (b==a+1 and d.get(a)=='yes')
        outs.append(summarize(handed(r,k,n,sh,tie)))
    return merge(outs,None), outs
def appliedB(k,n,tie='strict'):
    j=bidx(n)
    # combos over all ranks' relevant flags
    keys=[];opts=[]
    for r in range(4):
        fl=reuse_flags(r,k)
        for i in (j-1,j):
            if 0<=i<9:
                keys.append((r,i)); opts.append(['yes','no'] if fl[i]=='amb' else [fl[i]])
    outs=[]
    for combo in itertools.product(*opts):
        d=dict(zip(keys,combo))
        # shares depends on rank: race.applied calls handed(r,...) and owner checks with same 'shares' fn without rank.
        # so evaluate manually per rank
        outs.append(applied_rankaware(k,n,d,tie))
    return merge(outs,None),outs
def applied_rankaware(k,n,d,tie):
    import race
    j=bidx(n); oP=boff(n); a,b=oP,oP+numel[n]
    R2={'correct':0,'unknown':1,'wrong':2}
    st='correct'
    for r in range(4):
        sh=lambda x,y,r=r: (y==x+1 and d.get((r,x))=='yes')
        h=summarize(handed(r,k,n,sh,tie))
        m={'intact':'correct','unknown':'unknown','corrupted':'wrong'}[h]
        if R2[m]>R2[st]: st=m
    # owner transfer
    for o in range(4):
        s=max(off[n],o*PS); e=min(off[n]+numel[n],(o+1)*PS)
        if s>=e: continue
        sh=lambda x,y,o=o: (y==x+1 and d.get((o,x))=='yes')
        F,H=B(o,k); f=F[j]; K=f['K'][n]; lo0,hi0=oP+s-off[n],oP+e-off[n]
        if f['multi']:
            RW=[op for (dst,s0,m),op in f['CB'] if s0<=lo0 and hi0<=s0+m][0]
        else: RW=f['A']
        if j+1<9 and sh(j,j+1):
            for q in buckets[j+1]:
                hq,oq,nq,_=H[q]
                if ov(lo0,hi0,oq,oq+nq):
                    r1=rel(hq,RW,tie); r2=rel(hq,K,tie)
                    if r1=='before': x='correct'
                    elif r1=='overlap' or r2=='overlap': x='unknown'
                    elif r2=='before': x='wrong'
                    else: x='correct'
                    if R2[x]>R2[st]: st=x
    return st
if __name__=='__main__':
    for r in range(4):
        for k in range(2,8): print(r,k,reuse_flags(r,k))
    Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/questions.json'))
    for q in Q['handed_over']:
        r,k,n=q['rank'],q['step'],q['tensor']
        if k<2: print(q,'not_recorded');continue
        print(q, handedB(r,k,n))
    for q in Q['applied']:
        k,n=q['step'],q['tensor']
        if k<2: print(q,'not_recorded');continue
        s,outs=appliedB(k,n); print(q,s,set(outs))
