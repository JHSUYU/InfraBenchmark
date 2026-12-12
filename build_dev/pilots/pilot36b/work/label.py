import json,sys
from parse import load, steps
def names():
    n=['out_bias','ln_f.weight','ln_f.bias']
    for b in range(5,-1,-1):
        n += [f'blocks.{b}.fc2.weight',f'blocks.{b}.fc2.bias',f'blocks.{b}.fc1.weight',f'blocks.{b}.fc1.bias',
              f'blocks.{b}.ln2.weight',f'blocks.{b}.ln2.bias',
              f'blocks.{b}.attn.in_proj_weight',f'blocks.{b}.attn.in_proj_bias',f'blocks.{b}.attn.out_proj.weight',f'blocks.{b}.attn.out_proj.bias']
        if b>0: n.append(f'blocks.{b}.sink')
        n += [f'blocks.{b}.ln1.weight',f'blocks.{b}.ln1.bias']
    n += ['pos','tok.weight']
    return n
NAMES=names()
assert len(NAMES)==82, len(NAMES)

def pushes(recs, lo, hi):
    """return list of dicts per push: idx of record s7, wait s22, copy op (or None)"""
    out=[]
    i=lo
    while i<hi:
        x=recs[i]
        if x['type']=='event_record' and x['stream']==7:
            j=i+1
            while j<hi and recs[j]['type'] not in ('event_wait','event_record','op'): j+=1
            if j<hi and recs[j]['type']=='event_wait' and recs[j]['stream']==22 and recs[j]['event']==x['event']:
                # next s22 op
                k=j+1
                while k<hi and not (recs[k]['type']=='op' and recs[k]['stream']==22): k+=1
                cp = k if (k<hi and recs[k]['name']=='aten::copy_') else None
                out.append(dict(rec=i,wait=j,copy=cp))
        i+=1
    return out

if __name__=='__main__':
    for r in range(4):
        recs=load(r)
        for s,(lo,hi) in enumerate(steps(recs)):
            p=pushes(recs,lo,hi)
            print(r,s,len(p), sum(1 for q in p if q['copy'] is None))

def labeled(recs, lo, hi):
    p=pushes(recs,lo,hi)
    for q,n in zip(p,NAMES): q['name']=n
    return p
