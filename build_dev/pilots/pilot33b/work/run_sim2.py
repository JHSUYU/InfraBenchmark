from alloc_sim import *
import collections, sys
L={
 'L5':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',OPTSZ)]},{'size':SEG,'blocks':[]}],
 'L6':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',OPTSZ)]},{'size':SEG,'blocks':[]},{'size':SEG,'blocks':[]}],
 'L7':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',OPTSZ)]}],
}
asked_local=[(3,2,'blocks.4.fc2.weight'),(0,3,'blocks.3.fc1.weight'),(1,6,'blocks.1.fc1.weight'),(2,4,'blocks.2.fc1.weight'),(2,7,'blocks.1.fc2.weight'),(0,1,'blocks.4.fc1.weight')]
asked_app=[(4,'blocks.3.fc1.weight'),(0,'blocks.4.fc2.weight'),(7,'blocks.4.fc1.weight'),(4,'blocks.5.fc2.weight')]
for lname,lay in L.items():
    res={r:analyze(r,lay) for r in range(4)}
    cnt=collections.Counter((k[1].split('.')[-2],v[0]) for r in res for k,v in res[r].items())
    print(lname,dict(cnt))
    for (r,s,n) in asked_local:
        print('  local',r,s,n,res[r][(s,n)])
    for (s,n) in asked_app:
        print('  applied',s,n,[res[r][(s,n)][0] for r in range(4)])
