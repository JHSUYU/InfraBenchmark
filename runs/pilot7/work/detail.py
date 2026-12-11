from analyze import *
def iv(op): return f"[{op['t_start_us']:.0f},{op['t_end_us']:.0f}]#{op['seq']}"
def show(r,step,k):
    B=DATA[r][step]; bk=B[k]
    print(f"rank{r} step{step} B{k+1} multi={bk['multi']} n={bk['n']}")
    print("  copies:", ", ".join(f"{nm}{iv(op)}" for nm,op in bk['copies'].items()))
    print("  div",iv(bk['div']), "cat", iv(bk['cat']) if bk['cat'] else None, "ar", iv(bk['ar']))
    print("  cbs", [(rg,iv(op)) for rg,op in bk['cbs']])
    print("  keeps", [(nm,rg,iv(op)) for nm,rg,op in bk['keeps']])
import sys
r,step,k=map(int,sys.argv[1:4])
for kk in range(k-1,k+2):
    if 0<=kk<9: show(r,step,kk)
