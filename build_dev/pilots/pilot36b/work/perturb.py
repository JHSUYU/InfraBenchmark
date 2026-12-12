import sys, json, collections
sys.path.insert(0,'.')
import run as R
import alloc_events as AE
orig_build=AE.build
cache={}
def cb(r):
    if r not in cache: cache[r]=orig_build(r)
    return cache[r]
Q=json.load(open('../app/questions.json'))
for delta in [-500,-100,-20,0,20,100,500,2000]:
    def b2(r, delta=delta):
        recs,ev,reads=cb(r)
        ev2=[]
        for (t,o,k,kw) in ev:
            if k=='free_pending':
                kw=dict(kw); kw['complete']=kw['complete']+delta
            ev2.append((t,o,k,kw))
        return recs,ev2,reads
    R.build=b2
    allres={}
    for r in range(4): allres.update(R.run(r,'R'))
    out=[]
    for e in Q['local_gradient']:
        if 'in_proj' in e['tensor']: continue
        out.append(allres[(e['rank'],e['step'],e['tensor'])][0][0])
    out.append('|')
    for e in Q['applied']:
        sts=[allres[(r,e['step'],e['tensor'])][0] for r in range(4)]
        out.append('w' if 'wrong' in sts else 'c')
    print(delta,' '.join(out))
