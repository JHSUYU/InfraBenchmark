from query import *
import sim
FS=FSZ
def mk(s1base, s2base, s3base=None, s3alloc=()):
    def init(pool):
        pool.add_segment('S1',s1base,20971520,[('dev',FS),('master',FS),('N0',L),('gflat',FS)])
        pool.add_segment('S2',s2base,20971520)
        if s3base is not None: pool.add_segment('S3',s3base,20971520,list(s3alloc))
    return init
G=1<<32
variants={
 'S1<S2':dict(init=mk(0,G)),
 'S2<S1':dict(init=mk(2*G,G)),
 'S1<S2<S3':dict(init=mk(0,G,2*G)),
 'S1<S3<S2':dict(init=mk(0,2*G,G)),
 'S3<S1<S2':dict(init=mk(G,2*G,0)),
 'S2<S1<S3':dict(init=mk(G,0,2*G)),
}
datas=[build(r) for r in range(4)]
table={}
for vn,kw in variants.items():
    res=[]
    for r in range(4): res+=sim.run(r,data=datas[r],**kw)
    lg,ap=evaluate(res)
    print(vn.ljust(10),' '.join(v[0] for q,v,x in lg),' | ',' '.join(v[0]+'('+''.join(c[0] for c in (vs or []))+')' for q,v,vs in ap))
