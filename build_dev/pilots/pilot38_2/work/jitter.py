import sys, bisect
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import actions, alloc_sim
from alloc_sim import *
orig_extract = actions.extract
QL=[(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
QA=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
def mk(mode):
    def ex(rank):
        recs, acts = orig_extract(rank)
        times=[(r.get('t_us', r.get('t_submit_us'))) for r in recs]
        # record host times in order
        acts=[dict(a) for a in acts]
        for a in acts:
            if a['kind']!='malloc': continue
            if mode=='Flate' and a['tag'].startswith('F') and a.get('info')!='buf_0':
                # move to just before next record after t
                t=a['t']
                nxt=min((x for x in times if x is not None and x>t+1), default=t)
                a['t']=nxt-0.3
            if mode=='OPearly' and 'op' in a:
                i=a['op']
                prev=recs[i-1]; pt=prev.get('t_us', prev.get('t_submit_us'))
                a['t']=pt+0.3
        acts.sort(key=lambda x:x['t'])
        return recs, acts
    return ex
res={}
for mode in ['base','Flate','OPearly']:
    alloc_sim.extract = orig_extract if mode=='base' else mk(mode)
    for rank in range(4):
        for r in alloc_sim.run(rank):
            res.setdefault((rank,r['step'],r['param']),{})[mode]=r['verdict']
names=['base','Flate','OPearly']
for q in QL: print('L',q,[res[q][n] for n in names])
for st,t in QA:
    print('A',st,t,[''.join(res[(r,st,t)][n][0] for r in range(4)) for n in names])
print('total diffs', {n:sum(1 for k in res if res[k][n]!=res[k]['base']) for n in names})
