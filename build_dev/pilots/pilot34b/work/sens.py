import pickle, copy
import sim2
from sim2 import *
F='free'; fp=6262272
L1=[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')],[(SEG,F)]]
base=pickle.load(open('events3.pkl','rb'))
def variant(name):
    out={}
    for r in range(4):
        ev=list(base[r])
        if name=='noSTEP': ev=[e for e in ev if not (e[0]=='alloc' and e[4][0]=='STEP') and not (e[0]=='free' and isinstance(e[2],tuple))]
        if name=='noT':
            tids={e[2] for e in ev if e[0]=='alloc' and e[4][0] in ('T1','T2','T3','T4')}
            ev=[e for e in ev if not (e[0] in('alloc','free','pfree') and e[2] in tids)]
        if name=='Yearly':
            # free Y right after X is pushed (before the realloc)
            ev2=[]
            for e in ev:
                ev2.append(e)
            ev=[]
            yfree={}
            for e in ev2:
                if e[0]=='free' and len(e)>3:
                    key=e[3][1:]
                    ev.append(e)
                    yid=[a[2] for a in ev2 if a[0]=='alloc' and a[4]==('Y',)+key][0]
                    ev.append(('free',e[1]+0.1,yid)); yfree[yid]=1
                elif e[0]=='free' and e[2] in yfree: continue
                else: ev.append(e)
        if name=='INPlate':
            ev=[(e[0],e[1]+3,)+e[2:] if (e[0]=='alloc' and e[4][0]=='INP') else e for e in ev]
        ev.sort(key=lambda e:e[1])
        out[r]=ev
    return out
qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
ap=[(2,2,'fc1'),(5,5,'fc1'),(0,3,'fc1'),(1,5,'fc2'),(7,2,'fc1')]
for name in ['base','noSTEP','noT','Yearly','INPlate']:
    sim2.allev=variant(name) if name!='base' else base
    res={}
    for r in range(4):
        w=sim2.run(r,L1,0)
        for k,v in w.items(): res[(r,)+k]=verdict(v)[0]
    loc=[res[q][:4] for q in qs]
    app=[]
    for s,b,wn in ap:
        vs=[res[(r,s,b,wn)] for r in range(4)]
        app.append('wron' if 'wrong' in vs else ('unkn' if 'unknown' in vs else 'corr'))
    print(name, 'local',loc,'applied',app)
