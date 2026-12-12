from sim import *
import alloc
# instrument Pool.process to record margins
margins=[]
orig=alloc.Pool.process
def process(self,t):
    for b in self.pending:
        margins.append((abs(b.comp-t), t, b.comp))
    return orig(self,t)
alloc.Pool.process=process
import sys
r=int(sys.argv[1])
data=build(r)
res=run(r,data=data)
margins.sort()
print('smallest margins (us):',[round(m[0],1) for m in margins[:15]])
