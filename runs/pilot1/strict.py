import json
exec(open('analyze.py').read().split('for r in range(4):')[0])
for r in range(4):
    recs=load(r)
    steps=[];cur=None
    for x in recs:
        if x['type']=='step_begin':
            cur=[];steps.append(cur)
        cur.append(x)
    for si,st in enumerate(steps):
        idx=[i for i,x in enumerate(st) if x.get('name')=='aten::mse_loss_backward'][0]
        end=[i for i,x in enumerate(st) if i>idx and x['type']=='sync_device'][0]
        region=st[idx+1:end]
        buckets=[]; b={'W':[], 'R':[]}; state='W'
        for x in region:
            if x['type']!='op': continue
            if x['stream']==20 and x['name']=='aten::div_': state='R'
            if state=='R' and x['stream']==7 and x['name']=='aten::copy_':
                buckets.append(b); b={'W':[], 'R':[]}; state='W'
            if x['stream']==7 and x['name']=='aten::copy_': b['W'].append(x)
            elif x['stream'] in (16,20): b['R'].append(x)
        buckets.append(b)
        for k in range(len(buckets)-2):
            for w in buckets[k+2]['W']:
                for rr in buckets[k]['R']:
                    if w['t_end_us'] <= rr['t_start_us']:
                        print(f"rank{r} step{si} STRICT bucket{k}->{k+2}: W seq{w['seq']} [{w['t_start_us']},{w['t_end_us']}] ends before R seq{rr['seq']} {rr['name']} s{rr['stream']} [{rr['t_start_us']},{rr['t_end_us']}]")
