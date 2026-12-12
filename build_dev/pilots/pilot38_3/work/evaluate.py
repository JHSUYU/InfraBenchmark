import json,sys
from sim import hazards
from model_order import owners, part, size, owned
RANK={'wrong':2,'unknown':1,'correct':0}
def per_param_status(res):
    # (k,param) -> list of (lo,hi,status) element intervals (non-correct only)
    st={}
    for x in res:
        for who,el,s in (('old',x['oel'],x['so']),('new',x['nel'],x['sn'])):
            if s=='correct': continue
            st.setdefault((x['k'],x[who]),[]).append((el[0],el[1],s,x))
    return st
def status_in(st,k,p,lo,hi):
    best='correct';why=[]
    for a,b,s,x in st.get((k,p),[]):
        if a<hi and b>lo:
            if RANK[s]>RANK[best]: best=s
            why.append((s,x))
    return best,why
def combine(sts):
    return max(sts,key=lambda s:RANK[s])
def evaluate(hold=True, verbose=True):
    Q=json.load(open('../app/questions.json'))
    ST={}
    for r in range(4):
        _,_,_,res=hazards(r,hold); ST[r]=per_param_status(res)
    def kept(r,step,mb,T):
        lo,hi=part(r,T)
        ss=[];why=[]
        for m in range(mb+1):
            s,w=status_in(ST[r],3*step+m,T,lo,hi); ss.append(s); why+=w
        return combine(ss),why
    out={'kept':[],'handed_over':[],'applied':[]}
    for q in Q['kept']:
        s,w=kept(q['rank'],q['step'],q['micro_batch'],q['tensor'])
        out['kept'].append(dict(q,value=s))
        if verbose: print('kept',q,s,[(a,b['k'],b['old'],b['new']) for a,b in w][:6])
    for q in Q['handed_over']:
        s,w=kept(q['rank'],q['step'],2,q['tensor'])
        out['handed_over'].append(dict(q,value=s))
        if verbose: print('handed',q,s,[(a,b['k'],b['old'],b['new']) for a,b in w][:6])
    # per-step summary of any wrong handed-over sums
    for q in Q['applied']:
        T=q['tensor'];step=q['step']
        ss=[kept(r,step,2,T)[0] for r in owners(T)]
        out['applied'].append(dict(q,value=combine(ss)))
        if verbose: print('applied(own sums only)',q,[(r,kept(r,step,2,T)[0]) for r in owners(T)])
    return out,kept
if __name__=='__main__':
    hold = not (len(sys.argv)>1 and sys.argv[1]=='nohold')
    out,kept=evaluate(hold)
    # summary of handed-over status per step
    from params import params
    for step in range(6):
        c={'wrong':0,'unknown':0,'correct':0}
        for r in range(4):
            for T in owned(r):
                c[kept(r,step,2,T)[0]]+=1
        print('step',step,'handed-over parts:',c)
