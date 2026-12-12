import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
from events import extract
# for each rank/step/block: G_in alloc host time, N_b (bucket freed at fc1.W pre-flush) completion, G1 copy start, G_in cat interval
for r in range(4):
    acts,copies=extract(r)
    for k in range(8):
        for b in range(6):
            nm=f'blocks.{b}.fc1.weight'
            cs,ce,csub=copies[(k,nm)]
            gin=[x for x in acts if x[1]=='alloc' and x[2]==f'{k}:blocks.{b}.attn.in_proj_weight'][0]
            # N_b: the bucket freed (dfree) right after the pre-flush alloc 'N@blocks.b.fc2.bias'
            idx=[i for i,x in enumerate(acts) if x[2]==f'{k}:N@blocks.{b}.fc2.bias'][0]
            nb=acts[idx+1]; assert nb[1]=='dfree'
            g1=[x for x in acts if x[1]=='alloc' and x[2]==f'{k}:{nm}'][0]
            delayed = cs>gin[4][1]
            print(r,k,b,'delayed' if delayed else '-------', 'NbDone<GinAlloc' if nb[4]<gin[0] else 'NbPending', round(gin[0]-nb[4]), 'copy',cs,'gin',gin[4])
