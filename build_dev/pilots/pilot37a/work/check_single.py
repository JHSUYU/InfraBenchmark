import sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from build import *
for r in range(4):
    R=build(r)
    for step in range(2,8):
        S=R[step]
        row=[]
        for k in range(9):
            f=S['fl'][k]
            nxt=BK[k+1][0]
            if not nxt: row.append(f'B{k}:--'); continue
            first=S['push'][nxt[0]]
            # host time of malloc ~ just before first push submit; compare with ar end
            row.append(f"B{k}{'M' if f['multi'] else 'S'}:{first['t_submit_us']-f['ar']['t_end_us']:+.0f}")
        print(r,step,' '.join(row))
