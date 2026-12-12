import pickle
import sim2
from sim2 import *
F='free'; fp=6262272
L1=[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')],[(SEG,F)]]
base=pickle.load(open('events3.pkl','rb'))
def shifted(dt_alloc):
    out={}
    for r in range(4):
        ev=[(e[0],e[1]+dt_alloc)+e[2:] if e[0]=='alloc' else e for e in base[r]]
        ev.sort(key=lambda e:e[1]); out[r]=ev
    return out
qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
ap=[(2,2,'fc1'),(5,5,'fc1'),(0,3,'fc1'),(1,5,'fc2'),(7,2,'fc1')]
for dt in [-30,-10,-5,-2,0,2,5]:
    sim2.allev=shifted(dt)
    res={}
    for r in range(4):
        w=sim2.run(r,L1,0)
        for k,v in w.items(): res[(r,)+k]=verdict(v)[0]
    loc=[res[q][:4] for q in qs]
    app=[]
    for s,b,wn in ap:
        vs=[res[(r,s,b,wn)][:1] for r in range(4)]
        app.append(''.join(vs))
    print(dt, 'local',loc,'applied per-rank',app)
