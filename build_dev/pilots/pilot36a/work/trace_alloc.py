import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
import sim2, sim3
from sim2 import Alloc
def run(r, variant, t0, t1):
    recs,ev=sim2.build_events(r,variant.get('tok','fwd'))
    A=Alloc(); live={}; Bord=[('B','init')]
    sim3.init_real(A,live,variant)
    base=min(b['seg'] for b in A.blocks)
    def show(b): return f"{(b['addr']-(1<<33))//1024 if b['addr']>=(1<<33) else 'A'+str((b['addr']-(1<<32))//1024)}k/{b['size']//1024}k"
    for t,o,kind,kw in ev:
        if kind=='alloc':
            A.process(t)
            if t0<=t<=t1:
                fr=[b for b in A.blocks if b['state']=='free']
                pend=[b for b in A.blocks if b['state']=='pending']
            b=A.malloc(kw['size'],t,kw['tag']); live[kw['tag']]=b
            if kw['tag'][0]=='B': Bord.append(kw['tag'])
            if t0<=t<=t1:
                print(f"{t:.0f} ALLOC {kw['tag']} -> {show(b)} | free: {[show(x) for x in fr]} pend: {len(pend)}")
        elif kind=='free':
            b=live.pop(kw['tag'])
            if t0<=t<=t1: print(f"{t:.0f} FREE {kw['tag']} {show(b)} {'prot' if kw.get('prot') else ''}")
            A.free(b,kw.get('prot',False),kw.get('avail'))
        elif kind=='freeB_old':
            k=Bord.pop(0); b=live.pop(k)
            if t0<=t<=t1: print(f"{t:.0f} FREE {k} {show(b)} {'prot' if kw.get('prot') else ''}")
            A.free(b,kw.get('prot',False),kw.get('avail'))
if __name__=='__main__':
    run(int(sys.argv[1]),eval(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]))
