import json,sys
from model import *
TR='/tmp/claude-15537507/s/242905464494/scratchpad/pilot6/app/trace/rank%d.jsonl'
def load(rank):
    return [json.loads(l) for l in open(TR%rank)]
def structure(rank):
    recs=load(rank)
    # step assignment
    step=1
    for r in recs:
        if r['type']=='op' and r['name']=='aten::embedding': step+=1
        r['step']=step
    # find flushes: ER on 7 followed directly by EW on 20 same event
    steps={}
    i=0
    n=len(recs)
    flushes=[]
    while i<n-1:
        a,b=recs[i],recs[i+1]
        if a['type']=='event_record' and a['stream']==7 and b['type']=='event_wait' and b['stream']==20 and a['event']==b['event']:
            flushes.append(i)
        i+=1
    return recs,flushes
def build(rank):
    recs,flushes=structure(rank)
    out={}
    # group flushes by step
    bystep={}
    for fi in flushes: bystep.setdefault(recs[fi]['step'],[]).append(fi)
    for st,fl in bystep.items():
        # backward start: nll_loss_backward op in this step
        bstart=None
        for r in recs:
            if r['step']==st and r['type']=='op' and r['name']=='aten::nll_loss_backward': bstart=r['seq']; break
        # end: first sync_device after last flush
        last=fl[-1]; bend=None
        for j in range(last,len(recs)):
            if recs[j]['type']=='sync_device': bend=j; break
        info={'flushes':[],'complete':bstart is not None}
        # stream-7 copies in backward
        lo = bstart if bstart is not None else 0
        copies=[r for r in recs[lo:fl[-1]] if r['type']=='op' and r['stream']==7 and r['name']=='aten::copy_' and r['step']==st]
        info['copies']=copies
        bounds=fl+[bend]
        for k,fi in enumerate(fl):
            seg=recs[fi:bounds[k+1]]
            ops20=[r for r in seg if r['type']=='op' and r['stream']==20]
            ops16=[r for r in seg if r['type']=='op' and r['stream']==16]
            info['flushes'].append({'idx':fi,'ops20':ops20,'ops16':ops16,'seg':seg})
        out[st]=info
    return recs,out
if __name__=='__main__':
    for rank in range(4):
        recs,out=build(rank)
        for st in sorted(out):
            info=out[st]
            print('rank',rank,'step',st,'complete',info['complete'],'nflush',len(info['flushes']),'ncopies7',len(info['copies']))
            print('    ', ['%s:%s'%(''.join(o['name'][6:9] for o in f['ops20']), len(f['ops16'])) for f in info['flushes']])
