from parse import *
from params import ps
import math
CHUNK=286720
numel=dict(ps)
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
def program():
    """expected host actions: ('push',name,copied) / ('flush',[names],used_buffer)"""
    acts=[]; q=[]; qn=0
    def flush():
        nonlocal q,qn
        if not q: return
        used=any(numel[p]<=CHUNK for p in q)
        acts.append(('flush',list(q),used)); q=[]; qn=0
    for p in push_order():
        n=numel[p]
        if qn+n>CHUNK and qn>0: flush()
        copied = qn+n<=CHUNK
        acts.append(('push',p,copied)); q.append(p); qn+=n
        if qn>=CHUNK: flush()
    flush()
    return acts
def s22_tokens(seg):
    """tokenize backward segment into push/flush actions with record refs"""
    toks=[]
    i=0; n=len(seg)
    pending_s7_events={}
    while i<n:
        d=seg[i]
        if d['type']=='event_record' and d['stream']==7:
            pending_s7_events[d['event']]=d
        if d['type']=='event_wait' and d['stream']==22 and d['event'] in pending_s7_events:
            # push: check whether next s22 op is a copy before any other s22 record
            rec=pending_s7_events.pop(d['event'])
            j=i+1; cp=None
            while j<n:
                e=seg[j]
                if e.get('stream')==22 or e['type'] in ('sync_event','sync_stream'):
                    if e['type']=='op' and e['name']=='aten::copy_' and e['stream']==22: cp=e
                    break
                if e['type']=='event_record' and e['stream']==7: break
                j+=1
            toks.append(('push',rec,d,cp))
            i+=1; continue
        if d['type']=='op' and d['stream']==26 and d['name']=='nccl::reduce_scatter_tensor':
            toks.append(('rs',d))
        i+=1
    return toks
