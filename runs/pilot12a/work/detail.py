import sys,json
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work')
from model_layout import *
from analyze import run
OUT={r:run(r)[0] for r in range(4)}
def show(r,s,t,ms=(0,1,2)):
    for m in ms:
        v=OUT[r].get((s,m,t))
        if not v: print(f"  r{r} s{s}m{m} {t}: no accumulate"); continue
        print(f"  r{r} s{s}m{m} {t}: {v[0]} add={v[2]}")
        for d in v[1]: print("      ",d)
for a in sys.argv[1:]:
    r,s,t=a.split(':'); show(int(r),int(s),t)
