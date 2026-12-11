from build import build,load
import json
for r in range(4):
    recs=load(r)
    bwd=[k for k,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::nll_loss_backward']
    for b in bwd:
        end=[k for k,d in enumerate(recs) if k>b and d['type']=='sync_device'][0]
        s=[recs[k] for k in range(b,end) if recs[k]['type'].startswith('sync')]
        ev=[recs[k] for k in range(b,end) if recs[k]['type'] in('event_record','event_wait')]
        print(r,b,end,len(s),s[:3])
