import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
import alloc
SEG=alloc.SEG
log=[]
oa=alloc.Pool.alloc; of=alloc.Pool.free
def la(self,size,name):
    fb=sorted((x.addr,x.size) for x in self.free_blocks())
    b=oa(self,size,name); log.append(('A',name,b.addr,b.size,fb)); return b
def lf(self,b):
    nm=b.name; a0=b.addr
    nb=of(self,b); log.append(('F',nm,a0,nb.addr,nb.size)); return nb
alloc.Pool.alloc=la; alloc.Pool.free=lf
INITS={'A':[[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7300480,'gbuf')],[('free',SEG)]],
      'C':[[('free',SEG)],[('alloc',6262080,'fp16'),('alloc',6262080,'master'),('alloc',1146880,'N0'),('alloc',7300480,'gbuf')],[('free',SEG)]]}
key,r,k,blocks=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4].split(',')
alloc.run(r,INITS[key])
on=False
for e in log:
    nm=e[1] or ''
    if nm.startswith(f'{k}:') and any(f'blocks.{b}.' in nm for b in blocks): on=True
    elif nm.startswith(f'{k}:'): on=False
    if on: print(e)
