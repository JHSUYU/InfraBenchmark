import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim import run, MiB
from events import FB
P=3*6262080
inits={
 'empty_Finit': [[(FB,'alloc','F_init'),(20*MiB-FB,'free',None)]],
 'persist+F': [[(P,'alloc','persist'),(FB,'alloc','F_init'),(20*MiB-P-FB,'free',None)]],
 'persist+F+free20': [[(P,'alloc','persist'),(FB,'alloc','F_init'),(20*MiB-P-FB,'free',None)],[(20*MiB,'free',None)]],
 'free20+persist+F': [[(20*MiB,'free',None)],[(P,'alloc','persist'),(FB,'alloc','F_init'),(20*MiB-P-FB,'free',None)]],
 'F_in_middle': [[(6262080,'alloc','p1'),(FB,'alloc','F_init'),(20*MiB-6262080-FB,'free',None)]],
 'twofree': [[(FB,'alloc','F_init'),(20*MiB-FB,'free',None)],[(20*MiB,'free',None)],[(20*MiB,'free',None)]],
 'exact_free_blocks': [[(FB,'free',None),(FB,'alloc','x1'),(FB,'free',None),(FB,'alloc','x2'),(FB,'alloc','F_init'),(20*MiB-5*FB,'alloc','x3')]],
}
Q=[(1,4,'blocks.2.fc1.weight'),(0,5,'blocks.1.fc1.weight'),(2,3,'blocks.2.fc2.weight'),(2,6,'blocks.4.fc1.weight'),(2,5,'blocks.4.fc2.weight'),(0,7,'blocks.1.fc2.weight')]
A=[(2,'blocks.4.fc1.weight'),(1,'blocks.2.fc1.weight'),(1,'blocks.5.fc1.weight'),(4,'blocks.0.fc2.weight'),(6,'blocks.4.fc2.weight')]
allres={}
for nm,init in inits.items():
    allres[nm]={r:run(r,init) for r in range(4)}
print('local:')
for r,s,p in Q:
    print(f'  r{r} s{s} {p:22s}', ' '.join(allres[nm][r][(s,p)][0][:4] for nm in inits))
print('applied (per-rank verdicts):')
for s,p in A:
    print(f'  s{s} {p:22s}', ' | '.join(''.join(allres[nm][r][(s,p)][0][0] for r in range(4)) for nm in inits))
print(list(inits))
