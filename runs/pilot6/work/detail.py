from analyze import *
def P(rank,seq):
    r=R[rank].recs[seq]
    return '%s@%d s%d [%.1f,%.1f]'%(r['name'].split('::')[1],seq,r['stream'],r['t_start_us'],r['t_end_us'])
def show(rank,step,k):
    d=R[rank].bops[step][k]
    print('rank',rank,'step',step,'bucket',BN[k],'n',d['n'],'cat',d['cat'])
    print('   DIV',P(rank,d['DIV']), ' CAT',P(rank,d['CAT']) if d['cat'] else '', ' AR',P(rank,d['AR']))
    for rg,s in d['CB']: print('   CB',rg,P(rank,s))
    for p,s in d['K'].items(): print('   K',p,P(rank,s))
    for p,s in d['W'].items(): print('   W',p,d['lay'][p],P(rank,s))
import sys
rank,step=int(sys.argv[1]),int(sys.argv[2])
for k in [int(x) for x in sys.argv[3]]:
    show(rank,step,k)
