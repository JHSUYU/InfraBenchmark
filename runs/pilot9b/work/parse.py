import json
base='/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/app/trace/'
def load(r):
    return [json.loads(l) for l in open(base+f'rank{r}.jsonl')]
def flush_idx(recs):
    res=[]
    for i,x in enumerate(recs):
        if x['type']=='event_record' and x['stream']==7 and i+1<len(recs) and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==20 and recs[i+1]['event']==x['event']:
            res.append(i)
    return res
def steps(recs):
    """return list of dicts per step: fwd index, flush indices, sync idx. Steps aligned so last is step 7."""
    fwd=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::embedding']
    fl=flush_idx(recs)
    return fwd,fl
