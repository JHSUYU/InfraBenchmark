from sim import *
import sys
def tr(r, step, s1_lower=True, upto=None):
    data=build(r)
    pool=Pool()
    b1=S1BASE if s1_lower else (1<<34)
    pool.add_segment('S1',b1,20971520,[('dev',FSZ),('master',FSZ),('N0',L),('gflat',FSZ)])
    pool.add_segment('S2',S2BASE,20971520)
    curN=[b for b in pool.segs['S1'] if b.name=='N0'][0]
    live={}; nN=0
    def show():
        out=[]
        for nm,bl in pool.segs.items():
            for b in bl:
                if nm=='S1' and b.name in ('dev','master','gflat'): continue
                if nm=='S1' and b.state=='free' and b.size<L: continue
                off=b.addr-(S2BASE if nm=='S2' else b1)
                out.append(f"{nm}:{off//512}:{b.size//512}:{b.state[0]}:{b.name or ''}")
        return ' '.join(out)
    for st in data:
        s=st['step']
        for (t,o,kind,kw) in st['events']:
            if kind=='alloc':
                b=pool.malloc(t,kw['size'],kw['name']); live[kw['name']]=b; lab=f"alloc {kw['name']}"
            elif kind=='allocN':
                nN+=1; b=pool.malloc(t,L,f'N{nN}'); newN=b; lab=f'allocN N{nN}'
            elif kind=='dfreeN':
                pool.dfree(curN,kw['comp']); lab=f'dfree {curN.name} comp={kw["comp"]}'; curN=newN
            elif kind=='free':
                b=live.pop(kw['name']); pool.free(b); lab=f"free {kw['name']}"
            elif kind=='dfree':
                b=live.pop(kw['name']); pool.dfree(b,kw['comp']); lab=f"dfree {kw['name']} comp={kw['comp']}"
            if s==step: print(f'{t:.1f}',lab.ljust(40),show())
        pool.flush_all()
        F=pool.malloc(st['cat']['t_submit_us'],FSZ,'F'); pool.free(F)
        if s==step: break
if __name__=='__main__':
    tr(int(sys.argv[1]),int(sys.argv[2]), s1_lower=(len(sys.argv)<4))
