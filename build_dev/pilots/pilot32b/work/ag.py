import json,sys
r=int(sys.argv[1])
recs=[json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/app/trace/rank{r}.jsonl')]
# for each nccl op, the event recorded on its stream right after (end event)
for i,x in enumerate(recs):
    if x['type']=='op' and x['name'].startswith('nccl::'):
        # find next event_record on same stream
        endev=None
        for y in recs[i+1:i+4]:
            if y['type']=='event_record' and y['stream']==x['stream']:
                endev=y['event']; break
        waits=[]
        # find waits on endev after, before it is re-recorded
        for y in recs[i+1:]:
            if y['type']=='event_record' and y['event']==endev and y['seq']>recs[i+1]['seq']+3: break
            if y['type']=='event_wait' and y['event']==endev: waits.append((y['seq'],y['stream']))
            if y['type']=='sync_event' and y['event']==endev: waits.append((y['seq'],'host'))
        print(x['seq'],x['name'],x['stream'],'end',endev,'waits',waits[:4])
