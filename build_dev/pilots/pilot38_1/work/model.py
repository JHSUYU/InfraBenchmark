from parse import *
# owned params per rank (param_is_owned): starts within partition or straddles its start
def is_owned(n,r):
    a=off[n]; b=a+numel[n]; s=r*PS; e=(r+1)*PS
    return (s<=a<e) or (a<s<b)
def spans(j):
    # dest spans for bucket j (0-based): list of (dest, start, numel) in buffer coords
    sp=[];cur=0;prev=None
    for n in buckets[j]:
        a=off[n]; b=a+numel[n]
        segs=[]
        for r in range(4):
            s=max(a,r*PS); e=min(b,(r+1)*PS)
            if s<e: segs.append((r,s-a,e-s))
        segs.sort(key=lambda t:t[1])
        for r,o,m in segs:
            if prev==r: sp[-1]=(r,sp[-1][1],sp[-1][2]+m)
            else: sp.append((r,cur,m))
            cur+=m;prev=r
    return sp
def boff(n):
    for bb in buckets:
        if n in bb:
            o=0
            for m in bb:
                if m==n: return o
                o+=numel[m]
def bidx(n):
    for j,bb in enumerate(buckets):
        if n in bb: return j
def build(r,k):
    S=steps(load(r)); bw,fl,hk,ev=analyze(S[k])
    F=[]
    for j,f in enumerate(fl):
        ops=[d for d in f['ops'] if d['type']=='op']
        D=[d for d in ops if d['name']=='aten::div_']
        C=[d for d in ops if d['name']=='aten::cat']
        A=[d for d in ops if d['name']=='nccl::all_reduce']
        cp=[d for d in ops if d['name']=='aten::copy_' and d['stream']==20]
        other=[d for d in ops if d not in D+C+A+cp]
        assert len(D)==1 and len(A)==1 and not other, (r,k,j,[o['name'] for o in other])
        sp=spans(j); multi=len(sp)>1
        assert multi==(len(C)==1),(r,k,j)
        cbs=[s for s in sp if s[0]==r] if multi else []
        owned=[n for n in buckets[j] if is_owned(n,r)]
        assert len(cp)==len(cbs)+len(owned),(r,k,j,len(cp),len(cbs),len(owned))
        N=sum(numel[n] for n in buckets[j])
        F.append(dict(j=j,D=D[0],C=C[0] if C else None,A=A[0],multi=multi,
                      CB=list(zip(cbs,cp[:len(cbs)])),K=dict(zip(owned,cp[len(cbs):])),N=N,host=f['start']['t_us']))
    H={}
    for idx,d in enumerate(hk):
        n=order[idx]; H[n]=(d,boff(n),numel[n],bidx(n))
    return F,H
if __name__=='__main__':
    for r in range(4):
        for k in range(2,8):
            F,H=build(r,k)
    print('ok')
