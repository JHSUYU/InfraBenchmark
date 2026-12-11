import sys
sys.path.insert(0,"/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/work")
from analyze import *
for r in range(4):
    so,res=get_pairs(r)
    print('rank',r)
    for m in (1,4,13):
        h2d,add,d2h=res[m]
        print('  micro',m,' '.join(f"{n.replace('blocks.','b').replace('attn.','')}:{numel[n]}:{int(h['t_end_us']-h['t_start_us'])}" for n,h in zip(so,h2d)))
