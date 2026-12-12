from events import S
import sys
import robust_presets as RP
from sim import run
r=int(sys.argv[1]); st=int(sys.argv[2]); pname=sys.argv[3]
p=RP.presets[pname]
recs,ev,allocs,gpos,A=run(r,p)
# print allocs of the step with offsets
for a in allocs:
    t,name,seg,off,size,idx=a
    s=None
    if name.startswith(('M:','G:','I:')): s=int(name.split(':')[1])
    elif name.startswith(('Tm','Te','Ta','Tc','O')): s=int(name[2:] if name[0]=='T' else name[1:])
    if s==st or (name.startswith('F') and s is None):
        pass
    print(f"{t:14.1f} {name:40s} seg{seg} {off/S:7.3f} {size/S:6.3f}")
