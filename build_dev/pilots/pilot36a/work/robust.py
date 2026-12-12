import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from sim2 import simulate, judge
from collections import Counter, defaultdict
LQ=[(3,5,'blocks.2.attn.in_proj_weight'),(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
AQ=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
seeds=[None]+list(range(int(sys.argv[1]) if len(sys.argv)>1 else 10))
tff=sys.argv[2] if len(sys.argv)>2 else 'fwd'
stat=defaultdict(Counter)
for sd in seeds:
    res={}
    for r in range(4):
        _,w,g=simulate(r,sd,tff)
        for tag,(v,who) in judge(w,g).items(): res[(r,tag[1],tag[2])]=v
    line=[]
    for q in LQ:
        v=res.get(q,'C(nc)'); stat[('L',)+q][v]+=1; line.append(v[0])
    for (s,n) in AQ:
        vs=[res[(r,s,n)] for r in range(4)]
        v='W' if 'W' in vs else ('?' if '?' in vs else 'C')
        stat[('A',s,n)][v]+=1; line.append(v+''.join(x[0] for x in vs))
    print(sd,' '.join(line))
for k,c in stat.items(): print(k,dict(c))
