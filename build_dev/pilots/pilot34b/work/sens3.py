import pickle
import sim2
from sim2 import *
F='free'; fp=6262272
L1=[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')],[(SEG,F)]]
base=pickle.load(open('events3.pkl','rb'))
def shifted(dta, dtf, dtd):
    out={}
    for r in range(4):
        ev=[]
        for e in base[r]:
            if e[0]=='alloc': e=(e[0],e[1]+dta)+e[2:]
            elif e[0]=='flush': e=(e[0],e[1]+dtf,e[2],e[3]+dtd,e[4])
            elif e[0]=='pfree': e=(e[0],e[1]+dtf,e[2],e[3]+dtd)
            elif e[0]=='free' and len(e)<=3: e=(e[0],e[1]+dtf)+e[2:]
            ev.append(e)
        ev.sort(key=lambda e:e[1]); out[r]=ev
    return out
qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
ap=[(2,2,'fc1'),(5,5,'fc1'),(0,3,'fc1'),(1,5,'fc2'),(7,2,'fc1')]
seen={}
for dta in [-20,-5,-1]:
  for dtf in [-200,-20,0,20,200,1000]:
    for dtd in [-5,0,5,50]:
        sim2.allev=shifted(dta,dtf,dtd)
        res={}
        for r in range(4):
            w=sim2.run(r,L1,0)
            for k,v in w.items(): res[(r,)+k]=verdict(v)[0]
        loc=tuple(res[q][:1] for q in qs)
        app=tuple(''.join(res[(r,s,b,wn)][:1] for r in range(4)) for s,b,wn in ap)
        seen.setdefault((loc,app),[]).append((dta,dtf,dtd))
for k,v in seen.items(): print(k, len(v), v[:6])
