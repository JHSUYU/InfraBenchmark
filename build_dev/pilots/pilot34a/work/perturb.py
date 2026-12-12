import sys; sys.path.insert(0,'.')
import sim, events
from sim import *
from sens import layouts, Q, AP
orig_extract=events.extract
def make_extract(dc):
    def ex(step,si):
        acts,info,last=orig_extract(step,si)
        acts=[(z[0],z[1],z[2],z[3]+dc) if z[1]=='dfree' else z for z in acts]
        return acts,info,last
    return ex
for dc in [-2000,-500,-100,-20,0,20,100,500,2000]:
    sim.extract=make_extract(dc)
    R={r:run(r,layouts['L1'])[0] for r in range(4)}
    print(dc,'LG',[R[r][(si,nm)][0][0] for r,si,nm in Q],'AP',[''.join(R[r][(si,nm)][0][0] for r in range(4)) for si,nm in AP])
