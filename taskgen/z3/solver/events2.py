# wrap events.build to add time windows (t_lo,t_hi) for allocs
from events import build as build1
from parse import load
_rc={}
def host_t(x):
    return x.get('t_submit_us', x.get('t_us'))
def build(r):
    if r in _rc: return _rc[r]
    recs,ev=build1(r)
    # map record index -> previous/next host time
    times=[host_t(x) for x in recs]
    out=[]
    for t,kind,args in ev:
        if kind=='alloc':
            name,size,idx,st=args
            if idx is not None:
                lo=times[idx-1] if idx>0 else t-1000; hi=t
            else:
                # F allocs (t = record t + .01) or buf_0 (t = mul submit - .5)
                # find record index with host time just <= t
                import bisect
                # records not sorted by time strictly; linear search near
                lo=t; hi=None
                # next record with host time > t
                # approximate: find smallest host time > t among records
                hi=min((tt for tt in times if tt>t+0.001), default=t+100)
                if name.startswith('F') and abs((t%1)-0.5)<1e-6:
                    pass
            out.append((t,kind,args,lo,hi))
        else:
            out.append((t,kind,args,None,None))
    _rc[r]=(recs,out)
    return recs,out
if __name__=='__main__':
    import sys
    for r in range(4):
        recs,ev=build(r)
        pend=[]; amb=[]
        for t,kind,args,lo,hi in ev:
            if kind=='pfree': pend.append((args[0],args[1]))
            if kind=='alloc':
                for n,tc in pend:
                    if lo<tc<=hi: amb.append((args[0],n,lo,tc,hi))
                pend=[p for p in pend if p[1]>hi]
        print(r,len(amb))
        for a in amb: print('   ',a)
