# Variant: no NCCL recordStream protection -> every next buffer aliases the previous one
import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/work')
from model import *
from analyze import DATA, iv, rel
import hazard as H
handed={}; owner={}
def add(d,k,seg,st,why): d.setdefault(k,[]).append((seg,st,why))
def run(ALIAS):
  for r in range(4):
    for step in range(2,8):
        for k in ALIAS:
            A=DATA[(r,step,k)]; B=DATA[(r,step,k+1)]
            layA,nA=A['layout'],A['n']; layB,nB=B['layout'],B['n']
            cat=A['catb']
            bounds={0,nA,nB}
            for (nm,o,c) in layA+layB: bounds|={o,o+c}
            spA=spans(buckets[k-1])
            for (rr,o,c) in spA: bounds|={o,o+c}
            bounds=sorted(bounds)
            D=iv(A['div']); RD=iv(A['cat']) if cat else iv(A['ar'])
            for a,b in zip(bounds[:-1],bounds[1:]):
                if a>=max(nA,nB): break
                pA,_=H.param_at(layA,a) if a<nA else (None,None)
                pB,_=H.param_at(layB,a) if a<nB else (None,None)
                if pB is not None:
                    W=iv([op for (lp,op) in B['W'] if lp[0]==pB][0])
                ownerA=None
                for (rr,o,c) in spA:
                    if o<=a<o+c: ownerA=rr
                if pA is not None:
                    if pB is None: st='intact'
                    else:
                        x=rel(W,D)
                        if x=='before': st='corrupted'
                        elif x=='overlap': st='unknown'
                        else:
                            y=rel(W,RD)
                            st={'before':'corrupted','overlap':'unknown','after':'intact'}[y]
                    add(handed,(r,step,pA),(a,b),st,'')
                    if ownerA==r and pB is not None:
                        ko=iv([op for (lp,op) in A['KO'] if lp[0]==pA][0])
                        if cat:
                            WR=iv([op for (s_,op) in A['CB'] if s_[1]<=a<s_[1]+s_[2]][0])
                        else:
                            WR=iv(A['ar'])
                        x=rel(W,WR)
                        if x=='before': st2='ok'
                        elif x=='overlap': st2='unknown'
                        else:
                            st2={'before':'wrong','overlap':'unknown','after':'ok'}[rel(W,ko)]
                        add(owner,(step,pA),(a,b),st2,f'rank{r}')
                if pB is not None:
                    if a>=nA: st='intact'
                    else:
                        if cat and ownerA==r:
                            WR=iv([op for (s_,op) in A['CB'] if s_[1]<=a<s_[1]+s_[2]][0])
                        elif not cat:
                            WR=iv(A['ar'])
                        else: WR=D
                        st={'before':'corrupted','overlap':'unknown','after':'intact'}[rel(W,WR)]
                        if st=='intact' and rel(W,D)!='after': st='unknown' if rel(W,D)=='overlap' else 'corrupted'
                    add(handed,(r,step,pB),(a,b),st,'')
