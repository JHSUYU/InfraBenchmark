import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from sens import row
from collections import Counter
cols=['L3,5,b2in','L1,1,b0f2','L0,4,b4f2','L1,6,b4f1','L0,3,b1f1','L2,2,b3f1','L2,7,b2f2','A5b4f2','A3b0f2','A1b4f1','A2b4f1','A1b5f1']
tal=[Counter() for _ in cols]
n=0
for hi in (False,True):
  for tok in ('fwd','bwd'):
    for seg2 in (True,False):
      for d in (0,10,50,200,1000):
        v=dict(segA_high=hi,tok=tok,seg2=seg2,delay=d)
        l=row(v); n+=1
        for i,x in enumerate(l): tal[i][x[0]]+=1
for c,t in zip(cols,tal): print(c,dict(t))
