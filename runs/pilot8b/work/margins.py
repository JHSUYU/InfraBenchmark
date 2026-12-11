import sys
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work')
from slots import window, ar_end, is_multi, simulate
for (r, s) in [(1,2),(1,5),(1,6),(2,2),(2,3),(2,4),(2,5),(2,6),(3,2),(3,6),(1,4),(3,3)]:
    print(f'rank {r} step {s}: slots {simulate(r,s)[:3]}')
    for c in range(1, 9):
        last, sub = window(r, s, c)
        print(f'   after flush {c} ({"multi" if is_multi(c) else "single"}): alloc window ({last:.0f},{sub:.0f})  AR{c} end {ar_end(r,s,c):.0f}')
