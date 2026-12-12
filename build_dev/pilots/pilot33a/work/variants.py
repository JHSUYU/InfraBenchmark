from query import *
import sim
FS=FSZ
def i_noS1(pool):
    pool.add_segment('S1',0,20971520,[('dev',FS),('master',FS),('gflat',FS)])
    pool.add_segment('S2',1<<32,20971520,[('N0',L)])
def i_noS1b(pool):
    pool.add_segment('S1',0,20971520,[('dev',FS),('master',FS),('gflat',FS)])
    pool.add_segment('S2',1<<32,20971520)
    pool.add_segment('S0',1<<36,20971520,[('N0',L),('x',20971520-L)])
variants={'S1low':dict(),'S1high':dict(s1_lower=False),'noS1':dict(init=i_noS1),'N0elsewhere':dict(init=i_noS1b),
          'S1low_shift20':dict(tshift=20.0),'S1high_shift20':dict(s1_lower=False,tshift=20.0)}
datas=[build(r) for r in range(4)]
table={}
for vn,kw in variants.items():
    res=[]
    for r in range(4): res+=sim.run(r,data=datas[r],**kw)
    lg,ap=evaluate(res)
    for q,v,x in lg: table.setdefault(('LG',q['rank'],q['step'],q['tensor']),[]).append(v[0])
    for q,v,vs in ap: table.setdefault(('AP',q['step'],q['tensor']),[]).append(v[0]+'('+(''.join(c[0] for c in vs) if vs else '')+')')
print(list(variants))
for k,v in table.items(): print(k,v)
