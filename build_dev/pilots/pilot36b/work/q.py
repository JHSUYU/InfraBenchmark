import sys; sys.path.insert(0,'.')
from label import *
import json
Q=json.load(open('../app/questions.json'))
cache={}
def get(r):
    if r not in cache:
        recs=load(r); st=steps(recs)
        lab={s:labeled(recs,lo,hi) for s,(lo,hi) in enumerate(st)}
        cache[r]=(recs,st,lab)
    return cache[r]
def show(r,s,name,n_after=14):
    recs,st,lab=get(r)
    q=[x for x in lab[s] if x['name']==name][0]
    i=q['rec']
    # producer: last s7 op before i
    j=i-1
    while not(recs[j]['type']=='op' and recs[j]['stream']==7): j-=1
    prod=recs[j]
    print(f"rank{r} step{s} {name}: producer {prod['name']} [{prod['t_start_us']},{prod['t_end_us']}] seq{prod['seq']}")
    if q['copy'] is not None:
        c=recs[q['copy']]
        print(f"   s22 copy seq{c['seq']} sub={c['t_submit_us']} [{c['t_start_us']},{c['t_end_us']}]")
        cend=c['t_end_us']; cstart=c['t_start_us']
    else:
        # find next s22 op
        k=q['wait']+1
        while not(recs[k]['type']=='op' and recs[k]['stream']==22): k+=1
        c=recs[k]; print(f"   (no copy) next s22 {c['name']} seq{c['seq']} [{c['t_start_us']},{c['t_end_us']}]")
        cend=c['t_end_us']; cstart=c['t_start_us']
    # s7 ops issued after push record
    k=i+1; cnt=0
    while k<len(recs) and cnt<n_after:
        x=recs[k]
        if x['type']=='op' and x['stream']==7:
            rel = 'BEFORE' if x['t_end_us']<cstart else ('AFTER' if x['t_start_us']>cend else 'OVERLAP')
            print(f"     s7 seq{x['seq']} {x['name']:<32} [{x['t_start_us']},{x['t_end_us']}] {rel} {x['kernels']}")
            cnt+=1
        k+=1
for e in Q['local_gradient']:
    show(e['rank'],e['step'],e['tensor'])
