import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
from alloc_sim import *
Pp=P
inits={
 'V1_X_low_hole': [[(Pp,'FP16'),(Pp,'MASTER'),(S,'Finit'),(SEG-2*Pp-S,'GRADFLAT')],[(SEG,None)]],
 'V3_nohole_Finit_inY': [[(Pp,'FP16'),(Pp,'MASTER'),(SEG-2*Pp,'GRADFLAT')],[(S,'Finit'),(SEG-S,None)]],
 'V6_nohole_Finit_alone': [[(Pp,'FP16'),(Pp,'MASTER'),(SEG-2*Pp,'GRADFLAT')],[(S,'Finit'),(SEG-S,'X2')],[(SEG,None)]],
}
def run2(rank, init, swap=False):
    return run(rank, init)
allres={}
for name,init in inits.items():
    for rank in range(4):
        for r in run(rank, init):
            allres.setdefault((rank,r['step'],r['param']),{})[name]=r['verdict']
# V2: Y below X: emulate by constructing Alloc with base addresses
import alloc_sim
class Alloc2(alloc_sim.Alloc):
    def __init__(self, init):
        self.segs=[]; self.next_addr=0; self.pending=[]
        # Y first (low), then X
        self.add_segment(init[1]); self.add_segment(init[0])
orig=alloc_sim.Alloc
alloc_sim.Alloc=Alloc2
for rank in range(4):
    for r in alloc_sim.run(rank, inits['V1_X_low_hole']):
        allres.setdefault((rank,r['step'],r['param']),{})['V2_Y_low_hole']=r['verdict']
alloc_sim.Alloc=orig
names=list(inits)+['V2_Y_low_hole']
diff=0
for k in sorted(allres):
    v=allres[k]
    vals=[v.get(n) for n in names]
    flag='' if len(set(vals))==1 else '  <-- differs'
    if flag: diff+=1
    print(k, vals, flag)
print('differing',diff,'of',len(allres))
