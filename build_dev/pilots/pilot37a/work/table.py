import sys, collections
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from analyze import *
T=[p for p in bwd_order() if p!='tok.weight']
for model in ['P','N']:
    ch=collections.Counter(); ca=collections.Counter()
    bybucket=collections.defaultdict(collections.Counter)
    for step in range(2,8):
        for p in T:
            for r in range(4):
                s=handed(model,r,step,p); ch[s]+=1; bybucket[(bucket_of(p),r)][s]+=1
            ca[applied(model,step,p)]+=1
    print(model,'handed',dict(ch),'applied',dict(ca))
    for k in range(9):
        print('   B%d'%k, ' '.join(f"r{r}:{dict(bybucket[(k,r)])}" for r in range(4)))
