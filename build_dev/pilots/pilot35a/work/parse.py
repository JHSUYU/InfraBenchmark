import json,sys
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/app/trace/'
def load(r):
    return [json.loads(l) for l in open(f'{BASE}rank{r}.jsonl')]

def numel(name):
    D=320;H=896;V=1024
    if name=='tok.weight': return V*D
    if name=='pos': return 32*D
    if name=='out_bias': return V
    if name.startswith('ln_f'): return D
    p=name.split('.',2)[2]
    return {'ln1.weight':D,'ln1.bias':D,'ln2.weight':D,'ln2.bias':D,'sink':D,
            'attn.in_proj_weight':3*D*D,'attn.in_proj_bias':3*D,'attn.out_proj.weight':D*D,'attn.out_proj.bias':D,
            'fc1.weight':H*D,'fc1.bias':H,'fc2.weight':D*H,'fc2.bias':D}[p]

def hook_order():
    o=['out_bias','ln_f.weight','ln_f.bias']
    for k in range(5,-1,-1):
        b=f'blocks.{k}.'
        o+= [b+'fc2.weight',b+'fc2.bias',b+'fc1.weight',b+'fc1.bias',b+'ln2.weight',b+'ln2.bias',
             b+'attn.in_proj_weight',b+'attn.in_proj_bias',b+'attn.out_proj.weight',b+'attn.out_proj.bias']
        if k>0: o.append(b+'sink')
        o+=[b+'ln1.weight',b+'ln1.bias']
    o+=['pos','tok.weight']
    return o
ORDER=hook_order()
assert len(ORDER)==82
CHUNK=286720

def expected_tokens():
    """sequence of (kind, info) for one backward"""
    toks=[]; q=[]
    def flush():
        if not q: return
        single = len(q)==1 and numel(q[0])%4==0
        if not single: toks.append(('cat',tuple(q)))
        toks.append(('div',tuple(q)))
        toks.append(('rs',tuple(q)))
        for p in sorted(q, key=lambda n: ORDER.index(n)):  # placeholder order, fixed later
            toks.append(('pcopy',p))
        toks.append(('flushend',tuple(q)))
        q.clear()
    for p in ORDER:
        n=numel(p); qn=sum(numel(x) for x in q)
        if qn+n>CHUNK and qn>0: flush()
        qn=sum(numel(x) for x in q)
        toks.append(('push',p))
        if qn+n<=CHUNK: toks.append(('qcopy',p))
        q.append(p)
        if sum(numel(x) for x in q)>=CHUNK: flush()
    flush()
    return toks

def step_regions(L):
    marks=[d['seq'] for d in L if d['type']=='op' and d['name']=='aten::nll_loss_forward']
    fa=[d['seq'] for d in L if d['type']=='op' and d['name']=='aten::_foreach_add_']
    return marks, fa

def parse_backward(L, start, end):
    """walk records start..end, align with expected tokens"""
    toks=expected_tokens()
    recs=L[start:end]
    out=[]  # list of (tok, record)
    ti=0
    i=0
    last_s7_record=None
    evstream={}
    extra=[]
    while i<len(recs):
        d=recs[i]
        if d['type']=='event_record' and d['stream']==7:
            last_s7_record=d
        if d['type']=='event_record': evstream[d['event']]=d['stream']
        if d['type']=='event_wait' and d['stream']==22 and evstream.get(d['event'])==7:
            # push
            assert toks[ti][0]=='push', (ti,toks[ti],d)
            out.append((toks[ti],d,last_s7_record)); ti+=1
        elif d['type']=='op' and d['stream'] in (22,26):
            if ti>=len(toks):
                extra.append(d); i+=1; continue
            k=toks[ti][0]
            nm=d['name']
            if k=='qcopy' or k=='pcopy': assert nm=='aten::copy_',(ti,toks[ti],d)
            elif k=='cat': assert nm=='aten::cat',(ti,toks[ti],d)
            elif k=='div': assert nm=='aten::div_',(ti,toks[ti],d)
            elif k=='rs': assert nm=='nccl::reduce_scatter_tensor',(ti,toks[ti],d)
            else: raise Exception((ti,toks[ti],d))
            out.append((toks[ti],d,None)); ti+=1
            while ti<len(toks) and toks[ti][0]=='flushend': ti+=1
        i+=1
    assert ti==len(toks),(ti,len(toks))
    parse_backward.extra=extra
    return out
