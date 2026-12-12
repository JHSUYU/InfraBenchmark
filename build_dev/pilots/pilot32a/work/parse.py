import json, sys
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/trace'
def load(r):
    return [json.loads(l) for l in open(f'{BASE}/rank{r}.jsonl')]

def numel_of(name):
    D=320;H=896;V=1024;C=32
    if name=='tok.weight': return V*D
    if name=='pos': return C*D
    if name=='out_bias': return V
    if name.startswith('ln_f'): return D
    p=name.split('.',2)[2]
    return {'sink':D,'ln1.weight':D,'ln1.bias':D,'ln2.weight':D,'ln2.bias':D,
            'attn.in_proj_weight':3*D*D,'attn.in_proj_bias':3*D,'attn.out_proj.weight':D*D,'attn.out_proj.bias':D,
            'fc1.weight':H*D,'fc1.bias':H,'fc2.weight':D*H,'fc2.bias':D}[p]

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

CHUNK=286720
def expected_buckets():
    # simulate push_grad_to_queue
    q=[];qn=0;buckets=[]
    for p in push_order():
        n=numel_of(p)
        if qn+n>CHUNK and qn>0:
            buckets.append(q); q=[];qn=0
        copied = qn+n<=CHUNK
        q.append((p,copied)); qn+=n
        if qn>=CHUNK:
            buckets.append(q); q=[];qn=0
    if q: buckets.append(q)
    return buckets

if __name__=='__main__':
    po=push_order(); print(len(po))
    bs=expected_buckets(); print(len(bs))
    for b in bs: print(b)
