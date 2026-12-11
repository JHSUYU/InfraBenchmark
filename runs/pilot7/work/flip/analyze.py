import json, sys
from parse import *
import parse
from extract import steps_of

TIE=[]
def rel(a,b,ctx=""):
    """order of op intervals a,b (dicts with t_start_us,t_end_us): 'before' if a ends before b starts, 'after', or 'overlap'"""
    if a['t_end_us']<b['t_start_us']: return 'before'
    if b['t_end_us']<a['t_start_us']: return 'after'
    if a['t_end_us']==b['t_start_us'] or b['t_end_us']==a['t_start_us']:
        TIE.append((ctx,a['seq'],b['seq']))
    return 'overlap'

def build(r):
    data={}
    sts=steps_of(r)
    for k,(st,en,fl,cg) in enumerate(sts):
        step=8-len(sts)+k
        B=[]
        for bi,bk in enumerate(BUCKETS):
            lay,n=bucket_layout(bk)
            copies=cg[bi]
            if bi<9:
                assert len(copies)==len(bk),(r,step,bi)
                cmap={name:copies[j] for j,name in enumerate(bk)}
            else:
                cmap={}
            f=fl[bi]
            sp=spans(bk)
            multi=len(sp)>1
            assert multi==(f['cat'] is not None)
            s20=list(f['s20copies'])
            cbs=[]
            if multi:
                for (p,lo,hi) in sp:
                    if p==r: cbs.append(((lo,hi),s20.pop(0)))
            keeps=[]
            for name in bk:
                if owned_by_rank(name,r): keeps.append((name,lay[name],s20.pop(0)))
            assert not s20,(r,step,bi)
            B.append(dict(names=bk,lay=lay,n=n,copies=cmap,div=f['div'],cat=f['cat'],ar=f['ar'],multi=multi,cbs=cbs,keeps=keeps))
        data[step]=B
    return data

def worst(sts):
    if 'bad' in sts: return 'bad'
    if 'unk' in sts: return 'unk'
    return 'ok'

def elem_handover(B,k,x,ctx):
    """status of handed-over value at bucket-k offset x: ok/bad/unk, with reasons"""
    bk=B[k]; reasons=[]
    name=next(nm for nm,(lo,hi) in bk['lay'].items() if lo<=x<hi)
    c=bk['copies'][name]
    sts=[]
    # 1. clobber by flush k-1 writes
    if k>0:
        pb=B[k-1]
        writes=[]
        if x<pb['n']:
            writes.append(('div%d'%k,pb['div']))
            if not pb['multi']: writes.append(('ar%d'%k,pb['ar']))
            for (lo,hi),op in pb['cbs']:
                if lo<=x<hi: writes.append(('cb%d'%k,op))
        for wn,w in writes:
            o=rel(w,c,ctx+f" prevwrite {wn} vs copy {name}")
            if o=='after': sts.append('bad'); reasons.append(f"{wn}(seq{w['seq']}) after own copy(seq{c['seq']})")
            elif o=='overlap': sts.append('unk'); reasons.append(f"{wn}(seq{w['seq']}) overlaps own copy(seq{c['seq']})")
    # 2. next bucket copy before the read
    if k+1<9:
        nb=B[k+1]
        if x<nb['n']:
            nname=next(nm for nm,(lo,hi) in nb['lay'].items() if lo<=x<hi)
            w=nb['copies'][nname]
            R=bk['cat'] if bk['multi'] else bk['ar']
            o=rel(w,R,ctx+f" nextcopy {nname} vs read")
            if o=='before': sts.append('bad'); reasons.append(f"next copy {nname}(seq{w['seq']}) before read(seq{R['seq']})")
            elif o=='overlap': sts.append('unk'); reasons.append(f"next copy {nname}(seq{w['seq']}) overlaps read(seq{R['seq']})")
    return worst(sts),reasons

def elem_ownerpath(B,k,x,r,ctx):
    bk=B[k]
    name=next(nm for nm,(lo,hi) in bk['lay'].items() if lo<=x<hi)
    K=next(op for nm,_,op in bk['keeps'] if nm==name)
    if bk['multi']:
        P=next(op for (lo,hi),op in bk['cbs'] if lo<=x<hi)
    else:
        P=bk['ar']
    if k+1<9 and x<B[k+1]['n']:
        nb=B[k+1]
        nname=next(nm for nm,(lo,hi) in nb['lay'].items() if lo<=x<hi)
        w=nb['copies'][nname]
        a=rel(w,P,ctx+" owner next vs P"); b=rel(w,K,ctx+" owner next vs K")
        if a=='before': return 'ok',[]
        if b=='after': return 'ok',[]
        if a=='after' and b=='before': return 'bad',[f"next copy {nname}(seq{w['seq']}) between P(seq{P['seq']}) and keep(seq{K['seq']})"]
        return 'unk',[f"next copy {nname}(seq{w['seq']}) vs P(seq{P['seq']})={a}, vs keep(seq{K['seq']})={b}"]
    return 'ok',[]

DATA={r:build(r) for r in range(4)}

def bucket_of(name):
    for k,bk in enumerate(BUCKETS):
        if name in bk: return k

def segments(B,k,lo,hi):
    """boundaries inside [lo,hi) where status could change"""
    pts={lo,hi}
    for kk in (k-1,k,k+1):
        if 0<=kk<len(B):
            for nm,(a,b) in B[kk]['lay'].items():
                for v in (a,b):
                    if lo<v<hi: pts.add(v)
            v=B[kk]['n']
            if lo<v<hi: pts.add(v)
            for (a,b),_ in B[kk]['cbs']:
                for v in (a,b):
                    if lo<v<hi: pts.add(v)
    return sorted(pts)

def handed_over(r,step,name,verbose=False):
    if step not in DATA[r]: return 'not_recorded',[]
    B=DATA[r][step]; k=bucket_of(name)
    lo,hi=B[k]['lay'][name]
    pts=segments(B,k,lo,hi)
    sts=[];info=[]
    for a,b in zip(pts,pts[1:]):
        s,why=elem_handover(B,k,a,f"r{r} s{step} {name}")
        sts.append(s); info.append(((a-lo,b-lo),s,why))
    return worst(sts),info

def applied(step,name):
    if any(step not in DATA[r] for r in range(4)): return 'not_recorded',[]
    k=bucket_of(name)
    lo,hi=DATA[0][step][k]['lay'][name]
    fa,fb=FLAT[name]
    pts=set()
    for r in range(4): pts|=set(segments(DATA[r][step],k,lo,hi))
    for p in range(1,4):
        v=lo+(p*PART-fa)
        if lo<v<hi: pts.add(v)
    pts=sorted(pts)
    sts=[];info=[]
    for a,b in zip(pts,pts[1:]):
        flat=fa+(a-lo); owner=flat//PART
        es=[]; why=[]
        for r in range(4):
            s,w=elem_handover(DATA[r][step],k,a,f"applied s{step} {name} r{r}")
            es.append(s); why+= [f"r{r}:"+x for x in w]
        s,w=elem_ownerpath(DATA[owner][step],k,a,owner,f"applied s{step} {name} owner{owner}")
        if s=='bad': es.append('bad')
        elif s=='unk': es.append('unk')
        why+=[f"owner r{owner}:"+x for x in w]
        st=worst(es); sts.append(st); info.append(((a-lo,b-lo),st,why))
    return worst(sts),info

if __name__=="__main__":
    q=json.load(open("../../app/questions.json"))
    for e in q['handed_over']:
        s,info=handed_over(e['rank'],e['step'],e['tensor'])
        print("HANDED",e,s)
        for seg in info: print("     ",seg)
    for e in q['applied']:
        s,info=applied(e['step'],e['tensor'])
        print("APPLIED",e,s)
        for seg in info: print("     ",seg)
    print("ties:",TIE)
