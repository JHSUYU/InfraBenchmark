import alloc_sim as A
from alloc_sim import *
import collections
GPB=20971520-2*OPTSZ-X
asked_local=[(3,2,'blocks.4.fc2.weight'),(0,3,'blocks.3.fc1.weight'),(1,6,'blocks.1.fc1.weight'),(2,4,'blocks.2.fc1.weight'),(2,7,'blocks.1.fc2.weight'),(0,1,'blocks.4.fc1.weight')]
asked_app=[(4,'blocks.3.fc1.weight'),(0,'blocks.4.fc2.weight'),(7,'blocks.4.fc1.weight'),(4,'blocks.5.fc2.weight')]
V={
 'base':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',GPB)]}],
 'freeBelow':[{'size':SEG,'blocks':[]},{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',GPB)]}],
 'F0end':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('G',OPTSZ),('F0',X)]}],
 'S0bigFree':[{'size':SEG,'blocks':[('P1',OPTSZ),('P2',OPTSZ),('F0',X),('G',OPTSZ)]},{'size':26214400,'blocks':[]}],
}
for tag,lay in V.items():
    res={r:analyze(r,lay) for r in range(4)}
    cnt=collections.Counter((k[1].split('.')[-2],v[0]) for r in res for k,v in res[r].items())
    line=[res[r][(s,n)][0][0] for (r,s,n) in asked_local]+['|']+[''.join(res[r][(s,n)][0][0] for r in range(4)) for (s,n) in asked_app]
    print(f"{tag:12s}",dict(cnt),' '.join(line))
