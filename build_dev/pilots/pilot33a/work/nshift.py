import timeline, sim, copy
from query import evaluate
from parse import load
def shifted(data,d):
    data=copy.deepcopy(data)
    for st in data:
        evs=set(x['ev']['t_us'] for x in st['acts'] if x['kind']=='flush')
        new=[]
        for (t,o,kind,kw) in st['events']:
            if kind in ('allocN','dfreeN','free','dfree'):
                for et in evs:
                    if 0<t-et<0.01: t=t+d; break
            new.append((t,o,kind,kw))
        new.sort(key=lambda e:(e[0],e[1]))
        st['events']=new
    return data
base=[timeline.build(r) for r in range(4)]
if __name__=='__main__':
    for d in [0,10,20,50,100,200,400]:
        datas=[shifted(b,d) for b in base]
        for lab,kw in [('S1low',{}),('S1high',dict(s1_lower=False))]:
            res=[]
            for r in range(4): res+=sim.run(r,data=datas[r],**kw)
            lg,ap=evaluate(res)
            print(d,lab.ljust(7),' '.join(v[0] for q,v,x in lg),' | ',' '.join(v[0]+'('+''.join(c[0] for c in (vs or []))+')' for q,v,vs in ap))
