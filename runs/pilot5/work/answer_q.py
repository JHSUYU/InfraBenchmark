import sys, json, pickle
sys.path.insert(0, '.')
from layout import *
ALL = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else 'all.pkl', 'rb'))
Q = json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/questions.json'))
verbose = '-v' in sys.argv
B = buckets(push_order())
bidx = {}
for j, b in enumerate(B):
    for n, _ in b['params']: bidx[n] = j
for q in Q['handed_over']:
    r, s, t = q['rank'], q['step'], q['tensor']
    if s < 2:
        print('HO', r, s, t, '-> not_recorded'); continue
    st, det = ALL[r][0][(s, t)]
    print('HO', r, s, t, 'bucket', bidx[t], '->', st)
    if verbose: 
        for d in det: print('      ', d)
for q in Q['applied']:
    s, t = q['step'], q['tensor']
    if s < 2:
        print('AP', s, t, '-> not_recorded'); continue
    ins = {r: ALL[r][0][(s, t)][0] for r in range(4)}
    outs = {x[0]: ALL[x[0]][1][(s, t)][0] for x in owners(t)}
    print('AP', s, t, 'bucket', bidx[t], 'in', ins, 'out', outs)
    if verbose:
        for r in range(4):
            for d in ALL[r][0][(s, t)][1]: print('      in', r, d)
        for r in outs:
            for d in ALL[r][1][(s, t)][1]: print('      out', r, d)
