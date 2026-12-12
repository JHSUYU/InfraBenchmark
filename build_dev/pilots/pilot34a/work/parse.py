import json
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot34a/app/trace'
def load(r):
    return [json.loads(l) for l in open(f'{BASE}/rank{r}.jsonl')]

def push_order():
    order=['out_bias','ln_f.weight','ln_f.bias']
    for k in range(5,-1,-1):
        b=f'blocks.{k}.'
        order+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.weight',b+'ln2.bias',
                 b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: order.append(b+'sink')
        order+=[b+'ln1.weight',b+'ln1.bias']
    order+=['pos','tok.weight']
    return order
ORDER=push_order()
assert len(ORDER)==82, len(ORDER)

def steps(recs):
    out=[];cur=[];state=0
    for d in recs:
        if state==2 and d['type']=='event_record' and d['stream']==18:
            out.append(cur);cur=[];state=0
        cur.append(d)
        if d['type']=='op' and d['name']=='aten::_foreach_add_': state=1
        if state==1 and d['type']=='sync_device': state=2
    out.append(cur)
    return out

def pushes(step):
    """return list of (index_in_step_list, pushinfo) for each push (records7 + waits22 pair)"""
    res=[]
    for i,d in enumerate(step):
        if d['type']=='event_wait' and d['stream']==22:
            # find matching record
            ev=d['event']
            j=i-1
            while j>=0 and not (step[j]['type']=='event_record' and step[j]['event']==ev): j-=1
            if step[j]['stream']==7:
                res.append(i)
    return res

def analyze_step(step):
    """For each push, return dict: name, wait_idx, copy op (or None)"""
    P=pushes(step)
    out=[]
    for n,i in enumerate(P):
        name=ORDER[n]
        # next s22 op after i
        j=i+1
        copy=None
        while j<len(step):
            d=step[j]
            if d['type']=='op' and d['stream']==22:
                if d['name']=='aten::copy_': copy=(j,d)
                break
            j+=1
        out.append(dict(name=name,widx=i,copy=copy))
    return out
