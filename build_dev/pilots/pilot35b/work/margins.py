from sim import _cache
from events import build
import sys
for r in range(4):
    recs,ev=build(r)
    pend=[]
    close=[]
    for t,kind,args in ev:
        if kind=='pfree': pend.append((args[0],args[1],t))
        if kind=='alloc':
            for (n,tc,tf) in pend:
                if abs(tc-t)<200 and tc>tf: close.append((args[0],t,n,tc,tc-t))
            pend=[p for p in pend if p[1]>t]
    print('rank',r,'near-ties(<200us):',len(close))
    for c in close[:40]: print('   ',c)
