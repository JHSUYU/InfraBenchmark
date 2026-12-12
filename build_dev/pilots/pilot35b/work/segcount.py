from sim2 import simulate
import robust_presets as RP
for r in range(4):
    recs,ev,allocs,gpos=simulate(r,RP.p_isolated_low_exact,{})
    segs=sorted(set(a[2] for a in allocs))
    mx=max(a[3]+a[4] for a in allocs if a[2]==1)
    print(r,'segments used',segs,'max end in seg1 (MB)',mx/2**20)
    # usage of seg0 hole
    print('   allocs in seg0:',[(a[1]) for a in allocs if a[2]==0][:30])
