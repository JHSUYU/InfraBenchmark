import itertools, json, collections
from sim2 import *
from parse import load, pushes
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot35b/app/questions.json'))
P={r:pushes(load(r)) for r in range(4)}
presets=dict(RP.presets); presets['base']=None
import sys
sel=sys.argv[1:] or list(presets)
for pname in sel:
    preset=presets[pname]
    per_rank={}
    for r in range(4):
        amb=amb_pairs(r)
        outs=collections.defaultdict(collections.Counter)
        for bits in itertools.product([True,False],repeat=len(amb)):
            choice=dict(zip(amb,bits))
            res=verdicts(r,preset,choice,P[r])
            for key,(v,d) in res.items(): outs[key][v]+=1
        per_rank[r]=outs
    print('==',pname)
    for e in Q['local_gradient']:
        c=per_rank[e['rank']].get((e['step'],e['tensor']))
        print('  L',e['rank'],e['step'],e['tensor'],dict(c) if c else 'not packed')
    for e in Q['applied']:
        print('  A',e['step'],e['tensor'],[dict(per_rank[r][(e['step'],e['tensor'])]) for r in range(4)])
