import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
import sim2
from sim2 import Alloc, SB, judge
from parse import NAMES
def init_real(A, live, variant):
    segA_addr = 1<<34 if variant.get('segA_high') else 1<<32
    seg2_addr = 1<<33
    segA=A.newseg(20*1048576, segA_addr)
    a1=A.malloc(12524544,-1,('init','dev+fp32'))
    b=A.malloc(SB,-1,('B','init')); live[('B','init')]=b
    a2=A.malloc(7300096,-1,('init','gradpart'))
    assert a1['seg']==segA_addr and b['seg']==segA_addr and a2['seg']==segA_addr, (a1,b,a2)
    if variant.get('seg2',True):
        A.newseg(25165824, seg2_addr)
    A.nextseg=1<<36
def simulate(r, variant, ev_cache={}):
    tff=variant.get('tok','fwd')
    key=(r,tff)
    if key not in ev_cache: ev_cache[key]=sim2.build_events(r,tff)
    recs,ev=ev_cache[key]
    A=Alloc(); live={}; writes=[]; gfree={}; Bord=[('B','init')]
    init_real(A,live,variant)
    for t,o,kind,kw in ev:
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
    return recs,writes,gfree,A
LQ=[(3,5,'blocks.2.attn.in_proj_weight'),(1,1,'blocks.0.fc2.weight'),(0,4,'blocks.4.fc2.weight'),(1,6,'blocks.4.fc1.weight'),(0,3,'blocks.1.fc1.weight'),(2,2,'blocks.3.fc1.weight'),(2,7,'blocks.2.fc2.weight')]
AQ=[(5,'blocks.4.fc2.weight'),(3,'blocks.0.fc2.weight'),(1,'blocks.4.fc1.weight'),(2,'blocks.4.fc1.weight'),(1,'blocks.5.fc1.weight')]
if __name__=='__main__':
    variants=[dict(),dict(tok='bwd'),dict(segA_high=True),dict(segA_high=True,tok='bwd'),dict(seg2=False),dict(seg2=False,tok='bwd')]
    for v in variants:
        res={}
        for r in range(4):
            _,w,g,A=simulate(r,v)
            for tag,(vv,who) in judge(w,g).items(): res[(r,tag[1],tag[2])]=vv
        line=[]
        for q in LQ: line.append(res.get(q,'c')[0])
        for (s,n) in AQ:
            vs=[res[(r,s,n)][0] for r in range(4)]
            line.append(('W' if 'W' in vs else '?' if '?' in vs else 'C')+''.join(vs))
        print(v,' '.join(line))
