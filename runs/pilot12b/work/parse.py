import json
from buckets import buckets, numel
from layout import owners
BK=buckets()
def load(r):
    return [json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
def parse(r):
    recs=load(r)
    # split micro-batches at event_wait on stream 22
    starts=[i for i,d in enumerate(recs) if d['type']=='event_wait' and d['stream']==22]
    assert len(starts)==18,len(starts)
    starts.append(len(recs))
    micros=[]
    for m in range(18):
        seg=recs[starts[m]:starts[m+1]]
        # flushes: start at nccl all_reduce on s14? use div_ on s18 as flush start
        flushes=[]
        cur=None
        accs=[]
        i=0
        while i<len(seg):
            d=seg[i]
            if d['type']=='op' and d['stream']==18 and d['name']=='aten::div_':
                cur={'div':d,'accs':[],'ops':[]}
                flushes.append(cur)
            if d['type']=='op' and d['stream']==22 and d['name']=='aten::copy_':
                cur['accs'].append({'copy':d})
            if d['type']=='op' and d['stream']==18 and d['name']=='aten::add_':
                cur['accs'][-1]['add']=d
            if cur is not None and d['type']=='op':
                cur['ops'].append(d)
            i+=1
        micros.append({'flushes':flushes,'recs':seg})
    return micros
def owned_in_bucket(r,b):
    return [p for p in BK[b] if any(o[0]==r for o in owners(p))]
if __name__=='__main__':
    for r in range(4):
        M=parse(r)
        bad=0
        for m,mb in enumerate(M):
            fl=mb['flushes']
            if len(fl)!=len(BK): print('rank',r,'micro',m,'nflush',len(fl)); bad+=1; continue
            for b,f in enumerate(fl):
                exp=len(owned_in_bucket(r,b))
                got=len(f['accs'])
                if got!=exp: print('rank',r,'micro',m,'bucket',b,'exp',exp,'got',got); bad+=1
        print('rank',r,'mismatches',bad)
