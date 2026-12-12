import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
import alloc
SEG=alloc.SEG
S1=[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7300480,'gbuf')]
inits={'A':[S1,[('free',SEG)]], 'B':[S1], 'C':[[('free',SEG)],S1]}
L=[(2,2,'blocks.5.attn.in_proj_weight'),(3,1,'blocks.3.fc2.weight'),(1,3,'blocks.1.fc1.weight'),(1,1,'blocks.5.fc1.weight'),(0,6,'blocks.3.fc1.weight'),(0,5,'blocks.5.fc1.weight'),(1,4,'blocks.0.fc1.weight')]
A=[(6,'blocks.4.fc1.weight'),(4,'blocks.2.fc2.weight'),(1,'blocks.5.attn.in_proj_weight'),(0,'blocks.0.fc2.weight'),(3,'blocks.4.fc1.weight')]
cols=[]
for ns in ('inc','dec'):
    alloc.NEWSEG=ns
    for key,init in inits.items():
        res={r:alloc.run(r,init) for r in range(4)}
        cols.append((key+'/'+ns,res))
print(' '*45,' '.join(c[0] for c in cols))
for (r,s,t) in L:
    print(f'local {r} {s} {t:32s}',' '.join(f"{c[1][r].get((s,t),'n/a'):7s}" for c in cols))
for (s,t) in A:
    print(f'appl  {s} {t:34s}',' '.join(''.join(c[1][r].get((s,t),'-')[0] for r in range(4)).ljust(7) for c in cols))
