import json
def load(r):
    return [json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
for r in range(4):
    recs=load(r)
    # split into steps
    steps=[];cur=None
    for x in recs:
        if x['type']=='step_begin':
            cur=[];steps.append(cur)
        cur.append(x)
    for si,st in enumerate(steps):
        # backward region: from first s7 copy_ (Memcpy DtoD) after mse_loss_backward to first sync_device after that
        ops=[x for x in st if x['type']=='op']
        # find mse_loss_backward index
        idx=[i for i,x in enumerate(st) if x.get('name')=='aten::mse_loss_backward'][0]
        end=[i for i,x in enumerate(st) if i>idx and x['type']=='sync_device'][0]
        region=st[idx+1:end]
        buckets=[]; b={'W':[], 'R':[]}
        state='W'
        for x in region:
            if x['type']!='op': continue
            if x['stream']==20 and x['name']=='aten::div_':
                state='R'
            if state=='R' and x['stream']==7 and x['name']=='aten::copy_':
                buckets.append(b); b={'W':[], 'R':[]}; state='W'
            if x['stream']==7 and x['name']=='aten::copy_':
                b['W'].append(x)
            elif x['stream'] in (16,20):
                b['R'].append(x)
        buckets.append(b)
        print(f"rank{r} step{si}: nbuckets={len(buckets)} W={[len(bb['W']) for bb in buckets]} R={[len(bb['R']) for bb in buckets]}")
        for k in range(len(buckets)-2):
            for w in buckets[k+2]['W']:
                for rr in buckets[k]['R']:
                    if w['t_start_us'] < rr['t_end_us']:
                        print(f"   HAZARD bucket{k}->{k+2}: W seq{w['seq']} {w['name']} s{w['stream']} [{w['t_start_us']},{w['t_end_us']}]  vs R seq{rr['seq']} {rr['name']} s{rr['stream']} [{rr['t_start_us']},{rr['t_end_us']}]")
