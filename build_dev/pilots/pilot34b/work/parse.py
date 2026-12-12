import json
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot34b/app/trace/rank{r}.jsonl')]

def segment(recs):
    """yield (step, phase, rec)"""
    step=-1; phase='pre'
    out=[]
    for d in recs:
        if d['type']=='op':
            n=d['name']
            if n=='aten::embedding' and d['stream']==7: step+=1; phase='F'
            elif n=='aten::nll_loss_backward': phase='B'
            elif n=='aten::embedding_dense_backward': phase='E'
        out.append((step,phase,d))
    return out

def pushes(recs):
    """find s22 copy_ ops that directly follow WAIT s22 on an event recorded on s7"""
    lastrec={}
    res=[]
    pending=None
    for i,d in enumerate(recs):
        t=d['type']
        if t=='event_record': lastrec[d['event']]=d['stream']
        if t=='event_wait' and d['stream']==22:
            pending = lastrec.get(d['event'])
        elif t=='op' and d['stream']==22:
            if pending==7: res.append(i)
            pending=None
    return res
