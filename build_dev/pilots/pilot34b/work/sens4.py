import pickle, json
import sim2
from sim2 import *
from parse import load
F='free'; fp=6262272
L1=[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')],[(SEG,F)]]
base=pickle.load(open('events3.pkl','rb'))
nexttime={}
for r in range(4):
    recs=load(r)
    ht=[(d.get('t_submit_us', d.get('t_us'))) for d in recs]
    nexttime[r]=ht
def build(alpha, dta):
    out={}
    for r in range(4):
        ht=nexttime[r]
        ev=[]
        shift_until=None; shift=0
        for e in base[r]:
            if shift_until is not None and e[0]=='free' and len(e)<=3 and e[1]<=shift_until:
                ev.append((e[0],e[1]+shift)+e[2:]); continue
            if e[0]=='flush':
                # endrec: find seq of the REC; we stored div op only; recompute: next host time after e[1]
                t=e[1]
                # find first host time > t in this rank's records
                import bisect
                nt=min(x for x in ht[e[4]['seq']:e[4]['seq']+40] if x>t+0.01) if any(x>t+0.01 for x in ht[e[4]['seq']:e[4]['seq']+40]) else t+100
                tt=t+alpha*(nt-t)
                shift=tt-t; shift_until=t+2
                e=(e[0],tt,e[2],e[3],e[4]); ev.append(e)
                continue
            if e[0]=='alloc': e=(e[0],e[1]+dta)+e[2:]
            ev.append(e)
        # frees after flush were at t+1 ; move them just after the flush realloc: recompute
        ev.sort(key=lambda e:e[1]); out[r]=ev
    return out
qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
ap=[(2,2,'fc1'),(5,5,'fc1'),(0,3,'fc1'),(1,5,'fc2'),(7,2,'fc1')]
seen={}
for alpha in [0.0,0.1,0.3,0.5,0.7,0.9,0.99]:
    for dta in [-20,-3]:
        sim2.allev=build(alpha,dta)
        res={}
        for r in range(4):
            w=sim2.run(r,L1,0)
            for k,v in w.items(): res[(r,)+k]=verdict(v)[0]
        loc=tuple(res[q][:1] for q in qs)
        app=tuple(''.join(res[(r,s,b,wn)][:1] for r in range(4)) for s,b,wn in ap)
        seen.setdefault((loc,app),[]).append((alpha,dta))
for k,v in seen.items(): print(k, v)
