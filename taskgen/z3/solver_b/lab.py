import json,sys
def names():
    order=['out_bias','ln_f.a','ln_f.b']
    for k in range(5,-1,-1):
        b=f'blocks.{k}.'
        order+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.a',b+'ln2.b',b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: order.append(b+'sink')
        order+=[b+'ln1.a',b+'ln1.b']
    order+=['pos','tok.weight']
    return order
NAMES=names()
assert len(NAMES)==82
def load(rank):
    import os
    return [json.loads(l) for l in open(os.path.join(os.environ.get('APP_DIR', '/app'), 'trace', f'rank{rank}.jsonl'))]
def steps(recs):
    starts=[i for i,r in enumerate(recs) if r['type']=='op' and r['name']=='aten::nll_loss_forward']
    ends=[i for i,r in enumerate(recs) if r['type']=='op' and r['name']=='aten::_foreach_add_']
    return list(zip(starts,ends))
def pushes(recs,a,b):
    res=[]
    i=a
    while i<b:
        r=recs[i]
        if r['type']=='event_record' and r['stream']==7 and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==22 and recs[i+1]['event']==r['event']:
            cp=None;k=i+2
            while k<b:
                q=recs[k]
                if q['type']=='op' and q['stream']==22:
                    if q['name']=='aten::copy_': cp=k
                    break
                if q['type']=='event_record' and q['stream']==7 and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==22: break
                k+=1
            res.append((i,cp))
            i+=2;continue
        i+=1
    return res
