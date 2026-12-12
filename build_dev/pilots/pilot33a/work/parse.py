import json,sys
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot33a/app/trace/'
def load(r):
    return [json.loads(l) for l in open(BASE+f'rank{r}.jsonl')]
def steps(recs):
    # split by nll_loss_forward index; step i spans from embedding fwd of step i to before embedding fwd of step i+1
    idx=[i for i,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::embedding']
    idx.append(len(recs))
    return [(idx[i],idx[i+1]) for i in range(len(idx)-1)]
