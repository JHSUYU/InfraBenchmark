import json,sys
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/app/trace/rank{r}.jsonl')]
for r in range(4):
    recs=load(r)
    print("RANK",r)
    s7copies=0; out=[]
    i=0
    while i<len(recs):
        d=recs[i]
        if d['type']=='op' and d['name']=='aten::copy_' and d['stream']==7: s7copies+=1
        if d['type']=='op' and d['name']=='aten::div_' and d['stream']==20:
            # look ahead
            j=i+1; cat=False; s20c=0; ar=None
            while j<len(recs):
                e=recs[j]
                if e['type']=='op' and e['name']=='aten::cat' and e['stream']==20: cat=True
                if e['type']=='op' and e['name']=='nccl::all_reduce': ar=e
                if e['type']=='op' and e['stream']==20 and e['name']=='aten::copy_': s20c+=1
                if e['type']=='op' and e['stream']==7: break
                if e['type'] in('sync_device',): break
                if e['type']=='event_record' and e['stream']==7: break
                j+=1
            print(f"  seq{d['seq']:5d} s7copies_before={s7copies:3d} cat={cat} s20copies={s20c}")
            s7copies=0
        if d['type']=='sync_device':
            print(f"  seq{d['seq']:5d} SYNC_DEVICE s7copies_since={s7copies}")
        if d['type']=='op' and d['name'].startswith('nccl::all_gather'):
            print(f"  seq{d['seq']:5d} ALLGATHER")
        if d['type']=='op' and d['name']=='aten::nll_loss_backward':
            print(f"  seq{d['seq']:5d} BACKWARD START"); s7copies=0
        i+=1
