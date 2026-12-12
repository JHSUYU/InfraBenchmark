import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
import alloc
SEG=alloc.SEG
inits={
 'A':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')],[('free',SEG)]],
 'B':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')]],
 'C':[[('free',SEG)],[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7303360,'gbuf')],[('free',SEG)]],
 'D':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',7303360+1146880,'gbuf')],[('alloc',1146880,'N0'),('free',SEG-1146880)]],
}
L=[(2,2,'blocks.5.attn.in_proj_weight'),(3,1,'blocks.3.fc2.weight'),(1,3,'blocks.1.fc1.weight'),(1,1,'blocks.5.fc1.weight'),(0,6,'blocks.3.fc1.weight'),(0,5,'blocks.5.fc1.weight'),(1,4,'blocks.0.fc1.weight')]
A=[(6,'blocks.4.fc1.weight'),(4,'blocks.2.fc2.weight'),(1,'blocks.5.attn.in_proj_weight'),(0,'blocks.0.fc2.weight'),(3,'blocks.4.fc1.weight')]
if __name__=="__main__":
  pass
res={key:{r:alloc.run(r,init) for r in range(4)} for key,init in inits.items()}
for (r,s,t) in L:
    print('local',r,s,t,[res[k][r].get((s,t),'n/a') for k in inits])
for (s,t) in A:
    print('applied',s,t,[[res[k][r].get((s,t),'n/a') for r in range(4)] for k in inits])
