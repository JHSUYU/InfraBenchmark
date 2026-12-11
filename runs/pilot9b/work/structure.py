import json, sys
base='/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/app/trace/'
for r in range(4):
    recs=[json.loads(l) for l in open(base+f'rank{r}.jsonl')]
    out=[]
    for i,x in enumerate(recs):
        t=x['type']
        if t=='op' and x['name'] in ('nccl::all_reduce','nccl::all_gather_into_tensor'):
            out.append(f"{x['seq']}:{x['name'][6:9]}")
        elif t=='op' and x['name']=='aten::embedding':
            out.append(f"{x['seq']}:FWD")
        elif t=='op' and x['name'] in ('aten::div_','aten::cat') and x['stream']==20:
            out.append(f"{x['seq']}:{x['name'][6:]}")
        elif t=='sync_device':
            out.append(f"{x['seq']}:SYNC")
        elif t=='sync_stream' and r!=0:
            out.append(f"{x['seq']}:ss{x['stream']}")
        elif t=='event_record' and x['stream']==7 and i+1<len(recs) and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==20:
            out.append(f"{x['seq']}:FLUSH")
    print('rank',r,len(recs))
    print(' '.join(out))
