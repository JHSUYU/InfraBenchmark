import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from parse import *
from model import *

def owned_by(r,name):
    return any(p==r for p,_,_ in owners(name))

def extract(r):
    """returns dict step -> list of 10 flush dicts"""
    recs=load(r)
    fl=flush_idx(recs)
    fwd=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::embedding']
    # group flushes into steps by counting from the end: 10 per step, last step = 7
    nfl=len(fl)
    res={}
    for j,fi in enumerate(fl):
        idx_from_end = nfl-1-j
        step = 7 - idx_from_end//10
        k = 10 - idx_from_end%10   # bucket number 1..10
        nxt = fl[j+1] if j+1<nfl else len(recs)
        # sync ops for this flush: stream 20/16 ops between fi and the first stream-7 op after
        ops20=[]; c7=[]
        for x in recs[fi:nxt]:
            if x['type']=='op' and x['stream'] in (20,16): ops20.append(x)
        # bucket copies: stream-7 copy_ ops before fi, after previous flush (or last nparams)
        res.setdefault(step,{})[k]=dict(fi=fi,ops20=ops20)
    # stream-7 copies per bucket
    for j,fi in enumerate(fl):
        idx_from_end = nfl-1-j
        step = 7 - idx_from_end//10
        k = 10 - idx_from_end%10
        prev = fl[j-1] if j>0 else 0
        cps=[x for x in recs[prev:fi] if x['type']=='op' and x['stream']==7 and x['name']=='aten::copy_']
        npar=len(layout[k-1]['params']) if k<10 else 0
        # bucket k's params copies: for k==1 last 12 copies; others: all copies between flush k-1 and flush k
        # (for k>=2, copies after flush k-1 belong to bucket k)
        if k==1:
            cps=cps[-npar:] if npar else []
        res[step][k]['copies7']=cps
    return res, recs

if __name__=='__main__':
    for r in range(4):
        res,recs=extract(r)
        for s in sorted(res):
            for k in sorted(res[s]):
                f=res[s][k]
                L=layout[k-1]
                ncat=sum(1 for x in f['ops20'] if x['name']=='aten::cat')
                ndiv=sum(1 for x in f['ops20'] if x['name']=='aten::div_')
                n20=sum(1 for x in f['ops20'] if x['name']=='aten::copy_')
                multi=len(L['spans'])>1
                exp20=(sum(1 for p,_,_ in L['spans'] if p==r) if multi else 0)+sum(1 for nm in L['params'] if owned_by(r,nm))
                expcat=1 if multi else 0
                n7=len(f['copies7']); exp7=len(L['params']) if k<10 else 0
                ok = (n20==exp20 and ncat==expcat and ndiv==1 and (n7==exp7))
                if not ok:
                    print('MISMATCH r',r,'step',s,'B',k,'cat',ncat,expcat,'c20',n20,exp20,'c7',n7,exp7,'div',ndiv)
        print('rank',r,'steps',sorted(res), {s:len(res[s]) for s in res})
