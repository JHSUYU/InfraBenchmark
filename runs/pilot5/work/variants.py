import sys, json
sys.path.insert(0, '.')
from layout import *
import analyze
from analyze import analyze_rank
Q = json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/questions.json'))

def answers(order):
    ALL = {r: analyze_rank(r, order) for r in range(4)}
    out = {}
    for q in Q['handed_over']:
        r, s, t = q['rank'], q['step'], q['tensor']
        out[('HO', r, s, t)] = 'not_recorded' if s < 2 else ALL[r][0][(s, t)][0]
    for q in Q['applied']:
        s, t = q['step'], q['tensor']
        if s < 2:
            out[('AP', s, t)] = 'not_recorded'; continue
        ins = {r: ALL[r][0][(s, t)][0] for r in range(4)}
        outs = {x[0]: ALL[x[0]][1][(s, t)][0] for x in owners(t)}
        out[('AP', s, t)] = (tuple(sorted(ins.items())), tuple(sorted(outs.items())))
    return out

orders = {}
for opo in [("attn.out_proj.bias", "attn.out_proj.weight"), ("attn.out_proj.weight", "attn.out_proj.bias")]:
    for lno in [("weight", "bias"), ("bias", "weight")]:
        orders[(opo[0][-4:], lno[0])] = push_order(opo, lno)
res = {}
for k, o in orders.items():
    analyze.EDGE.clear()
    res[k] = answers(o)
    print(k, 'edges', len(analyze.EDGE))
keys = list(res[list(res)[0]].keys())
for q in keys:
    vals = set(str(res[k][q]) for k in res)
    if len(vals) > 1:
        print('DIFF', q)
        for k in res: print('    ', k, res[k][q])
print('done')
