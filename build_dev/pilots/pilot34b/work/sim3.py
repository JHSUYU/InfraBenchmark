import pickle
import sim2
from sim2 import *
F='free'
fp=6262272
def segA_full(): return [(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')]
variants={
 'L1':[segA_full(),[(SEG,F)]],
 'L1rev':[[(SEG,F)],segA_full()],
 'L1b':[segA_full(),[(SMALL*2,'fixed'),(SEG-2*SMALL,F)]],
 'L1c':[segA_full(),[(SEG-2*SMALL,F),(2*SMALL,'fixed')]],
 'L1d':[segA_full(),[(4*SMALL,F),(SMALL+512,'fixed'),(SEG-5*SMALL-512,F)]],
 'L1e':[segA_full(),[(SEG,F)],[(SEG,F)]],
 'L1f':[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,F)],[(SEG,F)]],
}
allres={}
for name,lay in variants.items():
    for r in range(4):
        w=sim2.run(r,lay,0)
        for k,v in w.items():
            allres.setdefault((r,)+k,{})[name]=verdict(v)
pickle.dump(allres,open('sim3res.pkl','wb'))
qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
qs+= [(r,2,2,'fc1') for r in range(4)]+[(r,5,5,'fc1') for r in range(4)]+[(r,0,3,'fc1') for r in range(4)]+[(r,1,5,'fc2') for r in range(4)]+[(r,7,2,'fc1') for r in range(4)]
for q in qs:
    print(q, ' '.join(f"{n}:{allres[q][n][0][:4]}" for n in variants))
