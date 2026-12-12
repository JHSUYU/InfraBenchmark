from timeline import *
from alloc import *
S1BASE=0; S2BASE=1<<32
def run(r, s1_lower=True, s2_extra=None, verbose=False, data=None, init=None, tshift=0.0):
    data=data or build(r)
    pool=Pool()
    b1=S1BASE if s1_lower else (1<<34)
    if init is None:
        pool.add_segment('S1',b1,20971520,[('dev',FSZ),('master',FSZ),('N0',L),('gflat',FSZ)])
        pool.add_segment('S2',S2BASE,20971520)
    else: init(pool)
    if s2_extra:
        for i,(nm,base,size,allocs) in enumerate(s2_extra): pool.add_segment(nm,base,size,allocs)
    blocks={}
    curN=[b for bl in pool.segs.values() for b in bl if b.name=='N0'][0]
    res=[]
    nN=[0]
    for st in data:
        s=st['step']
        hist=[]  # (time, kind, block addr range, name)
        live={}
        for (t,o,kind,kw) in st['events']:
            if kind=='alloc':
                b=pool.malloc(t-tshift,kw['size'],kw['name']); live[kw['name']]=b
                hist.append((t,'alloc',b.addr,b.size,kw['name'],kw['writer']))
            elif kind=='allocN':
                nN[0]+=1
                b=pool.malloc(t,L,f'N{nN[0]}')
                hist.append((t,'allocN',b.addr,b.size,b.name,None))
                newN=b
            elif kind=='dfreeN':
                pool.dfree(curN,kw['comp']); curN=newN
            elif kind=='free':
                b=live.pop(kw['name']); hist.append((t,'free',b.addr,b.size,kw['name'],None)); pool.free(b)
            elif kind=='dfree':
                b=live.pop(kw['name']); hist.append((t,'dfree',b.addr,b.size,kw['name'],None)); pool.dfree(b,kw['comp'])
        assert not live,live
        pool.flush_all()
        # optimizer step flatten
        F=pool.malloc(st['cat']['t_submit_us'],FSZ,'F'); pool.free(F)
        if verbose:
            print('step',s); pool.dump()
        # analyze victims
        for vname,cp in st['victims'].items():
            # find victim alloc and free
            ia=[i for i,h in enumerate(hist) if h[1]=='alloc' and h[4]==vname][0]
            ifr=[i for i,h in enumerate(hist) if h[1]=='free' and h[4]==vname][0]
            va,vs=hist[ia][2],hist[ia][3]
            writers=[]
            for h in hist[ifr+1:]:
                if h[1]=='alloc' and h[2]<va+vs and va<h[2]+h[3]:
                    writers.append(h)
                # stop if N occupies whole range? keep scanning anyway
            verdict='correct'; wl=[]
            for h in writers:
                w=h[5]
                wl.append((h[4],w['seq'],w['t_start_us'],w['t_end_us']))
                if w['t_end_us']<cp['t_start_us']: verdict='wrong'; break
                elif w['t_start_us']<=cp['t_end_us'] and verdict!='wrong': verdict='unknown'
            res.append(dict(rank=r,step=s,victim=vname,verdict=verdict,copy=(cp['seq'],cp['t_start_us'],cp['t_end_us']),writers=wl,addr=va))
    return res
if __name__=='__main__':
    import sys
    for r in range(4):
        res=run(r, verbose=(r==0 and len(sys.argv)>1))
        for x in res:
            print(x['rank'],x['step'],x['victim'],x['verdict'],x['copy'],x['writers'][:2],hex(x['addr']))
