import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import actions, alloc_sim
from alloc_sim import *
orig_extract = actions.extract
Pp=P
QL=[(3,5,'blocks.2.attn.in_proj_weight'),(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
QA=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
def mk(drop_tags=(), drop_finit=False):
    def ex(rank):
        recs, acts = orig_extract(rank)
        out=[]
        for a in acts:
            if drop_finit and a['tag']=='Finit': continue
            if any(a['tag'].startswith(d) for d in drop_tags): continue
            out.append(a)
        return recs, out
    return ex
class AllocLowY(alloc_sim.Alloc):
    def __init__(self, init):
        self.segs=[]; self.next_addr=0; self.pending=[]
        self.add_segment(init[1]); self.add_segment(init[0])
variants = {
 'V1': (default_init(), {}, alloc_sim.Alloc),
 'V2_holeAbove': (default_init(), {}, AllocLowY),
 'V7_empty': ([], dict(drop_finit=True), alloc_sim.Alloc),
 'V7b_onlyY': ([[(SEG,None)]], dict(drop_finit=True), alloc_sim.Alloc),
 'V1_noP': (default_init(), dict(drop_tags=('P',)), alloc_sim.Alloc),
 'V7_noP': ([], dict(drop_finit=True, drop_tags=('P',)), alloc_sim.Alloc),
 'V1_noTok': (default_init(), dict(drop_tags=('Mtok','E','A','Ctok')), alloc_sim.Alloc),
 'V7_noTok_noP': ([], dict(drop_finit=True, drop_tags=('Mtok','E','A','Ctok','P')), alloc_sim.Alloc),
}
res={}
for name,(init,kw,AC) in variants.items():
    alloc_sim.extract = mk(**kw)
    alloc_sim.Alloc = AC
    for rank in range(4):
        for r in alloc_sim.run(rank, init):
            res.setdefault((rank,r['step'],r['param']),{})[name]=r['verdict']
alloc_sim.Alloc = alloc_sim.__dict__['Alloc']
names=list(variants)
print('variants', names)
for q in QL:
    if q in res: print('L', q, [res[q][n] for n in names])
    else: print('L', q, 'unpacked')
for st,t in QA:
    row=[]
    for n in names:
        vs=[res[(r,st,t)][n] for r in range(4)]
        v='wrong' if 'wrong' in vs else ('unknown' if 'unknown' in vs else 'correct')
        row.append(v+':'+''.join(x[0] for x in vs))
    print('A', st, t, row)
# overall differences count vs V1
for n in names:
    d=sum(1 for k in res if res[k][n]!=res[k]['V1'])
    print(n, 'differs from V1 in', d)
