import sys, copy
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import actions, alloc_sim
from alloc_sim import *
orig_extract = actions.extract
def variant(mode):
    def ex(rank):
        recs, acts = orig_extract(rank)
        acts = [dict(a) for a in acts]
        if mode == 'M_early':
            # free M right after the clone malloc
            for a in acts:
                if a['kind']=='free' and a['tag'].startswith('M:'):
                    cm = next(b for b in acts if b['kind']=='malloc' and b['tag']=='C'+a['tag'][1:])
                    a['t'] = cm['t'] + 0.2
        if mode == 'no_buf0':
            # F0 freed (deferred) at first flush instead of end of backward
            for si in set(a['step'] for a in acts):
                f0 = next(a for a in acts if a['kind']=='malloc' and a.get('info')=='buf_0' and a['step']==si)
                end = next(a for a in acts if a['kind']=='dfree' and a['tag']==f0['tag'])
                first = next(a for a in acts if a['kind']=='malloc' and a['step']==si and a['tag'].startswith('F') and a is not f0 and a['t']>f0['t'])
                # done = done time of the next dfree recorded at the same flush
                nxt = next(a for a in acts if a['kind']=='dfree' and a['step']==si and a['t']>first['t'])
                end['t'] = first['t'] + 0.05
                end['done'] = nxt['done']
        acts.sort(key=lambda x: x['t'])
        return recs, acts
    return ex
res = {}
for mode in ['base','M_early','no_buf0']:
    alloc_sim.extract = orig_extract if mode=='base' else variant(mode)
    for rank in range(4):
        for r in alloc_sim.run(rank):
            res.setdefault((rank, r['step'], r['param']), {})[mode] = r['verdict']
n=0
for k in sorted(res):
    v = res[k]
    if len(set(v.values()))>1:
        n+=1; print(k, v)
print('diff', n)
