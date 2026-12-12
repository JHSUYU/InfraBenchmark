import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
import sim2, sim3
from sim2 import Alloc, judge
from sim3 import LQ, AQ
def simulate(r, variant):
    recs,ev=sim2.build_events(r,variant.get('tok','fwd'))
    d=variant.get('delay',0.0)
    ev2=[]
    for (t,o,kind,kw) in ev:
        if kw.get('prot'): kw=dict(kw); kw['avail']=kw['avail']+d
        ev2.append((t,o,kind,kw))
    A=Alloc(); live={}; writes=[]; gfree={}; Bord=[('B','init')]
    sim3.init_real(A,live,variant)
    for t,o,kind,kw in ev2:
        if kind=='alloc':
            b=A.malloc(kw['size'],t,kw['tag']); live[kw['tag']]=b
            writes.append((b['addr'],b['size'],kw['tag'],kw['writer'],t))
            if kw['tag'][0]=='B': Bord.append(kw['tag'])
        elif kind=='free':
            b=live.pop(kw['tag'])
            if 'copy' in kw: gfree[kw['tag']]=(b['addr'],b['size'],t,kw['copy'])
            A.free(b,kw.get('prot',False),kw.get('avail'))
        elif kind=='freeB_old':
            k=Bord.pop(0); b=live.pop(k); A.free(b,kw.get('prot',False),kw.get('avail'))
    return writes,gfree
def row(v):
    res={}
    for r in range(4):
        w,g=simulate(r,v)
        for tag,(vv,who) in judge(w,g).items(): res[(r,tag[1],tag[2])]=vv
    line=[res.get(q,'c')[0] for q in LQ]
    for (s,n) in AQ:
        vs=[res[(r,s,n)][0] for r in range(4)]
        line.append(('W' if 'W' in vs else '?' if '?' in vs else 'C')+''.join(vs))
    return line
if __name__=='__main__':
    for hi in (False,True):
        for d in (0,20,200,2000,20000):
            v=dict(segA_high=hi,delay=d)
            print(v,' '.join(row(v)))
