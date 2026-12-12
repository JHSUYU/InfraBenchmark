import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import alloc_sim
from alloc_sim import *
Pp=P
X=[(Pp,'FP16'),(Pp,'MASTER'),(S,'Finit'),(SEG-2*Pp-S,'GRADFLAT')]
Y=[(SEG,None)]
QL=[(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
QA=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
def mkA(order, newbase):
    class A(alloc_sim.Alloc):
        def __init__(self, init):
            self.segs=[]; self.pending=[]; self.next_addr=0
            bases={}
            for name, base in order:
                self.add_segment({'X':X,'Y':Y}[name], base=base)
            self.next_addr=newbase
    return A
variants={
 'V1 X<Y<new': ([('X',0),('Y',100*MB)], 200*MB),
 'V2 Y<X<new': ([('Y',0),('X',100*MB)], 200*MB),
 'V8 new<Y<X': ([('Y',5000*MB),('X',6000*MB)], 0),
 'V8b new<X<Y': ([('X',5000*MB),('Y',6000*MB)], 0),
 'V9 X<new noY': ([('X',0)], 200*MB),
 'V10 new<X noY': ([('X',5000*MB)], 0),
 'V11 Y<new<X': ([('Y',0),('X',5000*MB)], 200*MB),
}
res={}
for name,(order,nb) in variants.items():
    alloc_sim.Alloc=mkA(order,nb)
    for rank in range(4):
        for r in alloc_sim.run(rank, []):
            res.setdefault((rank,r['step'],r['param']),{})[name]=r['verdict']
names=list(variants)
for q in QL: print('L',q,[res[q][n][0] for n in names])
for st,t in QA:
    print('A',st,t,[''.join(res[(r,st,t)][n][0] for r in range(4)) for n in names])
for n in names: print(n,'diff vs V1',sum(1 for k in res if res[k][n]!=res[k][names[0]]))
