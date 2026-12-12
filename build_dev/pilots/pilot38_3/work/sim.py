import sys
from parse import analyze, FL
from model_order import prefetch_list, owners, size, part, owned
from alloc import Allocator

def run(r, hold_local=True, verbose=False):
    A=analyze(r)
    al=Allocator()
    stg={}       # (k,param) -> dict(block,ptr,nbytes,h2d,add,d2h,freed_at)
    events=[]    # chronological list for 'freed before'
    t=0
    live_boundary=[]
    for k,b in enumerate(A):
        step,micro,msid=b['step'],b['micro'],b['msid']
        boundary=micro==2
        accumulate = msid>0
        pre=[n for n,_ in b['pre']]
        held=pre[-1] if (pre and hold_local) else None
        for n,op in b['pre']:
            blk=al.malloc(size[n]*4,(k,n))
            stg[(k,n)]=dict(blk=blk,ptr=blk.ptr,nb=size[n]*4,h2d=op,alloc_t=t,free_t=None,pre=True); t+=1
        pending_free=[]
        for f in range(10):
            fd=b['flushes'][f]
            if f==9 and held is not None and not boundary:
                # optimizer.backward() returned: local 'staging' gone
                if (k,held) in stg and stg[(k,held)]['free_t'] is None and stg[(k,held)].get('flush_done'):
                    al.release(stg[(k,held)]['blk']); stg[(k,held)]['free_t']=t; t+=1
            if not accumulate: continue
            h2d=dict(fd['h2d']); add=dict(fd['add']); d2h=dict(fd['d2h'])
            for n in fd['own']:
                if n in pre:
                    e=stg[(k,n)]
                else:
                    blk=al.malloc(size[n]*4,(k,n))
                    e=stg[(k,n)]=dict(blk=blk,ptr=blk.ptr,nb=size[n]*4,h2d=h2d[n],alloc_t=t,free_t=None,pre=False); t+=1
                e['add']=add[n]; e['d2h']=d2h[n]; e['flush']=f
            # end of flush
            for n in fd['own']:
                stg[(k,n)]['flush_done']=True
            if not boundary:
                for n in fd['own']:
                    if hold_local and n==held and f<9: continue
                    al.release(stg[(k,n)]['blk']); stg[(k,n)]['free_t']=t; t+=1
        if boundary:
            for (kk,n),e in stg.items():
                if kk==k and e['free_t'] is None:
                    al.release(e['blk']); e['free_t']=t; t+=1
        # sanity: everything of this backward freed if not boundary
        for (kk,n),e in stg.items():
            if kk==k: assert e['free_t'] is not None,(r,k,n)
    return A,stg,al

def iv(op): return (op['t_start_us'],op['t_end_us'])

def hazards(r, hold_local=True):
    A,stg,al=run(r,hold_local)
    res=[]   # (k, victim param, elem range in param, status, role, other param, detail)
    keys=sorted(stg, key=lambda x:stg[x]['alloc_t'])
    for kn in keys:
        N=stg[kn]
        if N['pre']: continue
        k=kn[0]
        for ko in keys:
            O=stg[ko]
            if ko[0]!=k or ko==kn: continue
            if O['free_t'] is None or O['free_t']>N['alloc_t']: continue
            X=max(O['ptr'],N['ptr']); Y=min(O['ptr']+O['nb'],N['ptr']+N['nb'])
            if X>=Y: continue
            h=iv(N['h2d']); a=iv(O['add']); d=iv(O['d2h'])
            zero_base = (k==0)
            # victim O
            if not zero_base:
                so = 'wrong' if h[1]<d[0] else ('correct' if h[0]>d[1] else 'unknown')
            else:
                if h[0]>a[1] and h[1]<d[0]: so='wrong'
                elif h[1]<a[0] or h[0]>d[1]: so='correct'
                else: so='unknown'
            sn = 'wrong' if h[1]<a[0] else ('correct' if h[0]>a[1] else 'unknown')
            oel=((X-O['ptr'])//4,(Y-O['ptr'])//4); nel=((X-N['ptr'])//4,(Y-N['ptr'])//4)
            res.append(dict(k=k,old=ko[1],new=kn[1],oel=oel,nel=nel,so=so,sn=sn,h=h,a=a,d=d,
                            of=O['flush'],nf=N['flush']))
    return A,stg,al,res

if __name__=='__main__':
    hold = not (len(sys.argv)>1 and sys.argv[1]=='nohold')
    for r in range(4):
        A,stg,al,res=hazards(r,hold)
        print('=== rank',r,'segments',al.nseg,'seg-order-sensitive choices',len(al.seg_order_sensitive))
        for x in al.seg_order_sensitive[:10]: print('   tie',x)
        for x in res:
            print('  k=%d step%d mb%d old=%s(f%d) el%s -> %s | new=%s(f%d) el%s -> %s | h=%s a=%s d=%s'%(
                x['k'],x['k']//3,x['k']%3,x['old'],x['of'],x['oel'],x['so'],x['new'],x['nf'],x['nel'],x['sn'],x['h'],x['a'],x['d']))
