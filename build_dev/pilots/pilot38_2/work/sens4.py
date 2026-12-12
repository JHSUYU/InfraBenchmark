import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import alloc_sim
from alloc_sim import *
Pp=P
X=[(Pp,'FP16'),(Pp,'MASTER'),(S,'Finit'),(SEG-2*Pp-S,'GRADFLAT')]
Y=[(SEG,None)]
QL=[(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
QA=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
def mkA(order, dec):
    class A(alloc_sim.Alloc):
        def __init__(self, init):
            self.segs=[]; self.pending=[]; self.next_addr=0
            for name, base in order:
                self.add_segment({'X':X,'Y':Y}[name], base=base)
            self.cur = 10000*MB
        def add_segment(self, parts, base=None):
            if base is None:
                if dec:
                    self.cur -= 100*MB; base=self.cur
                else:
                    self.cur += 100*MB; base=self.cur
            sid=len(self.segs); blocks=[]; a=base
            for size,tag in parts:
                blocks.append(Blk(a,size,sid,alloc=tag is not None,tag=tag)); a+=size
            self.segs.append(blocks); return sid
    return A
variants={
 'inc X<Y<new': ([('X',0),('Y',100*MB)], False),
 'dec X<Y, new below': ([('X',20000*MB),('Y',30000*MB)], True),
 'dec new<Y<X': ([('Y',20000*MB),('X',30000*MB)], True),
 'dec X<new<Y?': ([('X',0),('Y',50000*MB)], True),
 'inc Y<X, new above': ([('Y',0),('X',100*MB)], False),
}
res={}
for name,(order,dec) in variants.items():
    alloc_sim.Alloc=mkA(order,dec)
    for rank in range(4):
        for r in alloc_sim.run(rank, []):
            res.setdefault((rank,r['step'],r['param']),{})[name]=r['verdict']
names=list(variants)
for q in QL: print('L',q,[res[q][n][0] for n in names])
for st,t in QA:
    print('A',st,t,[''.join(res[(r,st,t)][n][0] for r in range(4)) for n in names])
for n in names: print(n,'diff vs first',sum(1 for k in res if res[k][n]!=res[k][names[0]]))
