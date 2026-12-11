import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/work')
from model import *
from analyze import DATA, iv, rel

RANK_ORDER={'intact':0,'unknown':1,'corrupted':2}
def worst(a,b): return a if RANK_ORDER[a]>=RANK_ORDER[b] else b

def param_at(lay,o):
    for (nm,off,c) in lay:
        if off<=o<off+c: return nm,off
    return None,None

# results: handed[(r,step,tensor)] = list of (segment, status) ; ownerpath[(step,tensor)] list
handed={}
owner={}
notes=[]
def add(dct,key,seg,st,why):
    dct.setdefault(key,[]).append((seg,st,why))

ALIAS_AFTER=(1,3,6)
for r in range(4):
    for step in range(2,8):
        for k in ALIAS_AFTER:
            A=DATA[(r,step,k)]; B=DATA[(r,step,k+1)]
            layA,nA=A['layout'],A['n']; layB,nB=B['layout'],B['n']
            bounds={0,nA,nB}
            for (nm,o,c) in layA+layB: bounds|={o,o+c}
            spA=spans(buckets[k-1])
            for (rr,o,c) in spA: bounds|={o,o+c}
            bounds=sorted(bounds)
            D=iv(A['div']); C=iv(A['cat'])
            for a,b in zip(bounds[:-1],bounds[1:]):
                if a>=max(nA,nB): break
                pA,_=param_at(layA,a) if a<nA else (None,None)
                pB,_=param_at(layB,a) if a<nB else (None,None)
                Wop=None
                if pB is not None:
                    Wop=[op for (lp,op) in B['W'] if lp[0]==pB][0]
                    W=iv(Wop)
                # which owner span covers a in bucket A
                ownerA=None
                for (rr,o,c) in spA:
                    if o<=a<o+c: ownerA=rr
                # --- bucket A handed over on rank r
                if pA is not None:
                    if pB is None: st,why='intact','no W'
                    else:
                        x=rel(W,D)
                        if x=='before': st,why='corrupted','W before div'
                        elif x=='overlap': st,why='unknown','W overlaps div'
                        else:
                            y=rel(W,C)
                            if y=='before': st,why='corrupted','W between div and cat'
                            elif y=='overlap': st,why='unknown','W overlaps cat'
                            else: st,why='intact','W after cat'
                    add(handed,(r,step,pA),(a,b),st,why+f' [W {pB}]')
                    # owner path for bucket A on rank r if r owns this element
                    if ownerA==r:
                        if pB is None: st2,why2='ok','no W'
                        else:
                            cb=[op for (s_,op) in A['CB'] if s_[1]<=a<s_[1]+s_[2]]
                            ko=[op for (lp,op) in A['KO'] if lp[0]==pA]
                            assert len(cb)==1 and len(ko)==1
                            CB=iv(cb[0]); KO=iv(ko[0])
                            x=rel(W,CB)
                            if x=='before': st2,why2='ok','W before copyback'
                            elif x=='overlap': st2,why2='unknown','W overlaps copyback'
                            else:
                                y=rel(W,KO)
                                if y=='before': st2,why2='wrong','W between copyback and keep-copy'
                                elif y=='overlap': st2,why2='unknown','W overlaps keep-copy'
                                else: st2,why2='ok','W after keep-copy'
                        add(owner,(step,pA),(a,b),st2,why2+f' rank{r} [W {pB}]')
                # --- bucket B handed over on rank r
                if pB is not None:
                    if a>=nA: st,why='intact','beyond A'
                    else:
                        if ownerA==r:
                            cb=[op for (s_,op) in A['CB'] if s_[1]<=a<s_[1]+s_[2]]
                            CB=iv(cb[0])
                            x=rel(W,CB)
                            if x=='before': st,why='corrupted','W before copyback (overwritten)'
                            elif x=='overlap': st,why='unknown','W overlaps copyback'
                            else: st,why='intact','W after copyback'
                        else:
                            x=rel(W,D)
                            if x=='before': st,why='corrupted','W before div (divided twice)'
                            elif x=='overlap': st,why='unknown','W overlaps div'
                            else: st,why='intact','W after div'
                    add(handed,(r,step,pB),(a,b),st,why+f' [A {pA} owner {ownerA}]')

def handed_status(r,step,t):
    if step<2: return 'not_recorded',[]
    segs=handed.get((r,step,t),[])
    st='intact'
    for s in segs: st=worst(st,s[1])
    return st,segs

def applied_status(step,t):
    if step<2: return 'not_recorded',[]
    # element-wise combination over segments
    s=start[t]; n=size[t]
    bounds={0,n}
    segsall=[]
    for r in range(4):
        for (seg,st,why) in handed.get((r,step,t),[]):
            # seg offsets are in bucket coordinates; convert to param coords
            pass
    # compute param offset in its bucket
    for bi,bk in enumerate(buckets):
        if t in bk:
            lay,_=layout(bk); off=[o for (nm,o,c) in lay if nm==t][0]
    pts=set([0,n])
    allsegs=[]
    for r in range(4):
        for (seg,st,why) in handed.get((r,step,t),[]):
            pts|={seg[0]-off,seg[1]-off}; allsegs.append(('h',r,seg[0]-off,seg[1]-off,st,why))
    for (seg,st,why) in owner.get((step,t),[]):
        pts|={seg[0]-off,seg[1]-off}; allsegs.append(('o',None,seg[0]-off,seg[1]-off,st,why))
    pts=sorted(pts)
    result='correct'; detail=[]
    for a,b in zip(pts[:-1],pts[1:]):
        est='correct'
        for (kind,r,sa,sb,st,why) in allsegs:
            if sa<=a and b<=sb:
                if kind=='h':
                    m={'intact':'correct','unknown':'unknown','corrupted':'wrong'}[st]
                else:
                    m={'ok':'correct','unknown':'unknown','wrong':'wrong'}[st]
                if m!='correct': detail.append((a,b,kind,r,st,why))
                order={'correct':0,'unknown':1,'wrong':2}
                if order[m]>order[est]: est=m
        order={'correct':0,'unknown':1,'wrong':2}
        if order[est]>order[result]: result=est
    return result,detail
