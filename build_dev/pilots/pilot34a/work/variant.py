import sys, random; sys.path.insert(0,'.')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import sim, events, rand_sens
from sim import *
from sens import Q, AP
from collections import Counter
orig=events.extract
def var_mfree_early(step,si):
    acts,info,last=orig(step,si)
    out=[]
    for z in acts:
        if z[1]=='free' and z[2].startswith('M:'):
            nm=z[2][2:]
            t=info[nm]['cp']['t_submit_us']+0.3
            out.append((t,)+z[1:])
        else: out.append(z)
    out.sort(key=lambda z:z[0])
    return out,info,last
def var_noT(step,si):
    acts,info,last=orig(step,si)
    out=[z for z in acts if not (z[2] in ('T_out','T_emb','T_sum'))]
    return out,info,last
for vname,vf in [('mfree_early',var_mfree_early),('noT',var_noT)]:
    sim.extract=vf
    cntL=[Counter() for _ in Q]; cntA=[Counter() for _ in AP]
    for seed in range(30):
        lf=rand_sens.rand_layout(seed)
        R={r:run(r,lf)[0] for r in range(4)}
        for i,(r,si,nm) in enumerate(Q): cntL[i][R[r][(si,nm)][0][0]]+=1
        for i,(si,nm) in enumerate(AP): cntA[i]['w' if any(R[r][(si,nm)][0][0]=='w' for r in range(4)) else 'c']+=1
    print(vname)
    for i,q in enumerate(Q): print(' LG',q,dict(cntL[i]))
    for i,q in enumerate(AP): print(' AP',q,dict(cntA[i]))
