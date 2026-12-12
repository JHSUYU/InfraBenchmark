import sys, json
from sim2 import simulate, verdicts
from parse import load, pushes
import robust_presets as RP
from names import names
from events import S
N=names()
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot35b/app/questions.json'))
P={r:pushes(load(r)) for r in range(4)}
def show(r,st,n,preset=RP.p_isolated_low_exact):
    recs,ev,allocs,gpos=simulate(r,preset,{})
    g=f'G:{st}:{n}'
    seg,off,size=gpos[g]
    k=N.index(n); i,nxt=P[r][st*82+k]; C=recs[nxt]
    tf=[t for t,kd,a,lo,hi in ev if kd=='free' and a[0]==g][0]
    print(f'== r{r} s{st} {n}: G at seg{seg} {off/S:.3f}S, freed t={tf}, C=[{C["t_start_us"]},{C["t_end_us"]}]')
    # print allocation events from tf until C end, seg-wise
    for (t,name,sg,of,sz,idx) in allocs:
        if tf< t < C['t_end_us']+1:
            ov = sg==seg and of<off+size and of+sz>off
            w = recs[idx] if idx is not None else None
            ws = f"run [{w['t_start_us']},{w['t_end_us']}]" if w else ''
            print(f'   {t:14.1f} {name:38s} seg{sg} {of/S:7.3f} {"<-- OVERLAPS G" if ov else ""} {ws}')
for e in Q['local_gradient']:
    if 'fc' in e['tensor']: show(e['rank'],e['step'],e['tensor'])
