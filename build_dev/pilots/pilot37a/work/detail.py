import sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from analyze import *
def iv(op): return f"[{op['t_start_us']:.1f},{op['t_end_us']:.1f}] seq{op['seq']}"
def show_flush(r,step,k):
    f=DATA[r][step]['fl'][k]
    print(f"   flush B{k} r{r} s{step}: div {iv(f['div'])}  {'cat '+iv(f['cat']) if f['cat'] else ''}  ar {iv(f['ar'])}")
    for role,op in f['roles']:
        print(f"      {role[0]} {role[1:]} {iv(op)}")
def show_push(r,step,k):
    o=0
    for q in BK[k][0]:
        print(f"      push {q:30s} buf[{o},{o+size[q]}) {iv(DATA[r][step]['push'][q])}")
        o+=size[q]
import sys
r,step,k=map(int,sys.argv[1:4])
show_flush(r,step,k)
print('   pushes of next bucket:')
show_push(r,step,k+1)
