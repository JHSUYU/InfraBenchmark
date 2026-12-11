import sys
from sim import run, classify
r=int(sys.argv[1]); ms=[int(x) for x in sys.argv[2].split(',')]
ev,A=run(r)
res=classify(ev,r)
B0=1<<40
for e in ev:
    if e['m'] in ms:
        st,why=res[(e['m'],e['p'])]
        print(f"m{e['m']} {e['p']:32s} seg{e['seg']} off={e['ptr']-B0:>11d} n={e['nbytes']:8d} part=({(e['part'][0]-e['ptr'])//4},{(e['part'][1]-e['ptr'])//4}) copy=[{e['copy']['t_start_us']:.0f},{e['copy']['t_end_us']:.0f}] add=[{e['add']['t_start_us']:.0f},{e['add']['t_end_us']:.0f}] {st} {[(w[0],w[1]) for w in why]}")
