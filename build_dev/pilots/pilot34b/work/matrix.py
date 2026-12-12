import pickle
import sim2
from sim2 import *
F='free'; fp=6262272
L1=[[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')],[(SEG,F)]]
L1rev=[[(SEG,F)],[(fp,'fixed'),(fp,'fixed'),(S,'B0'),(SEG-2*fp-S,'fixed')]]
for name,lay in (('L1',L1),('L1rev',L1rev)):
    print(name)
    res={}
    for r in range(4):
        w=sim2.run(r,lay,0)
        for k,v in w.items(): res[(r,)+k]=verdict(v)
    for r in range(4):
        for s in range(8):
            row=[]
            for b in range(6):
                row.append(res[(r,s,b,'fc2')][0][0]+res[(r,s,b,'fc1')][0][0])
            print(' ',r,s,' '.join(row))
    pickle.dump(res,open(f'matrix_{name}.pkl','wb'))
