import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse2 import *
po=push_order()
data={r:analyze(r) for r in range(4)}
def show(r,step,tensor):
    recs,pushes,flushes=data[r]
    j=step*82+po.index(tensor)
    p=pushes[j]
    c=recs[p['copy']]
    s7=[d for d in recs if d['type']=='op' and d['stream']==7 and d['t_submit_us']>c['t_submit_us'] and d['t_start_us']<c['t_end_us']]
    print(f"== r{r} s{step} {tensor} copy#{c['seq']} sub={c['t_submit_us']:.0f} gpu=[{c['t_start_us']:.0f},{c['t_end_us']:.0f}]")
    for d in s7:
        print(f"    {d['seq']:6d} {d['name']:30s} sub={d['t_submit_us']:.0f} [{d['t_start_us']:.0f},{d['t_end_us']:.0f}]")
args=sys.argv[1:]
show(int(args[0]),int(args[1]),args[2])
