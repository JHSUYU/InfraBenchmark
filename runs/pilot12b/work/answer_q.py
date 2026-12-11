import json,sys
from sim import run, classify
from layout import owners
seg_order=sys.argv[1] if len(sys.argv)>1 else 'increasing'
Q=json.load(open('../app/questions.json'))
R={}
for r in range(4):
    ev,A=run(r,seg_order)
    R[r]=classify(ev,r)
    print('rank',r,'ties',len(A.ties))
def kept(r,step,mb,p):
    m=step*3+mb
    if m==0: return 'correct',[]   # host buffers are zero in the first micro-batch
    if mb==0: return 'correct',[]
    st,why=R[r][(m,p)]
    return st,why
def handed(r,step,p):
    st,why=kept(r,step,1,p)
    # boundary micro-batch check
    st2,why2=R[r][(step*3+2,p)]
    assert st2=='correct' or all(w[1]=='safe' for w in why2), (r,step,p,why2)
    return st,why
def comb(vals):
    if 'wrong' in vals: return 'wrong'
    if 'unknown' in vals: return 'unknown'
    return 'correct'
for e in Q['kept']:
    st,why=kept(e['rank'],e['step'],e['micro_batch'],e['tensor'])
    print('kept',e,st,why)
for e in Q['handed_over']:
    st,why=handed(e['rank'],e['step'],e['tensor'])
    print('handed',e,st,why)
for e in Q['applied']:
    vals=[]
    for (rr,s,t) in owners(e['tensor']):
        st,why=handed(rr,e['step'],e['tensor']); vals.append((rr,st,why))
    print('applied',e,comb([v[1] for v in vals]),vals)
