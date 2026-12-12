import sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from analyze import *
bad=0
for r in range(4):
    for step in range(2,8):
        S=DATA[r][step]
        for k in range(9):
            f=S['fl'][k]; seq0=f['ev_s7']['seq']
            pl=BK[k][0]
            last=S['push'][pl[-1]]['seq']
            if last>seq0: bad+=1; print('last push after flush',r,step,k)
            if k+1<9 and BK[k+1][0]:
                first=S['push'][BK[k+1][0][0]]['seq']
                if first<f['ar']['seq']: bad+=1; print('next push before flush end',r,step,k)
                # the push that triggered the flush should be the very next s7 copy after the flush
        # oversize flush B9 after B8
print('violations',bad)
