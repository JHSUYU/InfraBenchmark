import sys
from evalr import *
st=int(sys.argv[1]); param=sys.argv[2]; model=sys.argv[3]
ci=find(st,param); o=poff(st,ci,param); n=NUMEL[param]
for r in range(4):
    vals={x:handed(r,st,ci,x,model) for x in range(o,o+n)}
    v1={x:(cond1(r,st,ci,x,True) if ci>0 else '-') for x in range(o,o+n)}
    v2={x:cond2(r,st,ci,x,True) for x in range(o,o+n)}
    print('rank',r,'handed',summarize(vals,o)[1][:5],'| shared prev',shared(model,r,st,ci-1) if ci>0 else None,'c1',summarize(v1,o)[1][:5],'| shared next',shared(model,r,st,ci),'c2',summarize(v2,o)[1][:5])
s0=START[param]
for p in range(4):
    xs=[x for x in range(o,o+n) if (s0+x-o)//PS==p]
    if xs:
        vals={x:kread(p,st,ci,x,model,param) for x in xs}
        print('owner',p,'kread',summarize(vals,o)[1][:5])
