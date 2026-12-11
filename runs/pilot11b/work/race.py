import json, sys
from parse import load
from params import PARAMS, SIZE, owned
import os
LNSWAP=os.environ.get('LNSWAP')=='1'
ORDER=['out_bias','ln_f.weight','ln_f.bias']
for b in range(5,-1,-1):
    p=f'blocks.{b}.'
    ORDER+=[p+x for x in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias',
            'attn.out_proj.bias','attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight','ln1.weight','ln1.bias']]
ORDER+=['pos','tok.weight']
if LNSWAP:
    O2=list(ORDER)
    for i,n in enumerate(O2):
        if n.endswith('.weight') and ('ln' in n.split('.')[-2] if n.count('.')>=1 else False):
            pass
    ORDER=[]
    i=0
    while i<len(O2):
        n=O2[i]
        if i+1<len(O2) and n.endswith('weight') and O2[i+1]==n[:-6]+'bias' and ('.ln' in n or n.startswith('ln_f')):
            ORDER+= [O2[i+1],n]; i+=2
        else:
            ORDER.append(n); i+=1
assert sorted(ORDER)==sorted(n for n,_ in PARAMS)

def micro_segments(recs):
    idx=[i for i,x in enumerate(recs) if x['type']=='event_wait' and x['stream']==24]+[len(recs)]
    return [recs[idx[i]:idx[i+1]] for i in range(len(idx)-1)]

def build(r):
    recs=load(r)
    segs=micro_segments(recs)
    ow={n:(so,ne) for n,so,ne in owned(r)}
    own_order=[n for n in ORDER if n in ow]
    res=[]
    for m,seg in enumerate(segs):
        step,mb=divmod(m,3)
        C=[x for x in seg if x['type']=='op' and x['stream']==24 and x['name']=='aten::copy_']
        A=[x for x in seg if x['type']=='op' and x['stream']==20 and x['name']=='aten::add_']
        assert len(C)==len(A), (r,m,len(C),len(A))
        if not C:
            res.append((step,mb,None)); continue
        assert len(C)==len(own_order),(r,m,len(C))
        items=[]
        for j,n in enumerate(own_order):
            items.append(dict(name=n,C=C[j],A=A[j],part=ow[n],size=SIZE[n]))
        res.append((step,mb,items))
    return res, own_order, segs

def status_of(items, j):
    """element-range status for param j: returns list of (lo,hi,status,cause)"""
    it=items[j]; so,ne=it['part']; a=it['A']
    marks=[]
    for k in range(j+1,len(items)):
        c=items[k]['C']; nk=items[k]['size']
        lo,hi=so,min(so+ne,nk)
        if lo>=hi: continue
        if c['t_end_us']<a['t_start_us']:
            st='wrong'
        elif c['t_start_us']>a['t_end_us']:
            st='ok'
        else:
            st='unknown'
        if st!='ok':
            marks.append((lo,hi,st,items[k]['name'],c['t_start_us'],c['t_end_us'],a['t_start_us'],a['t_end_us']))
    return marks
if __name__=='__main__':
    r=int(sys.argv[1])
    res,own_order,segs=build(r)
    print('rank',r,'owned order',own_order)
    for step,mb,items in res:
        if items is None:
            print(step,mb,'no accumulation'); continue
        for j,it in enumerate(items):
            mk=status_of(items,j)
            c,a=it['C'],it['A']
            print(f"s{step} mb{mb} {it['name']:<30} size={it['size']:>8} part={it['part']} C[{c['t_submit_us']:.0f} {c['t_start_us']:.0f}-{c['t_end_us']:.0f}] A[{a['t_submit_us']:.0f} {a['t_start_us']:.0f}-{a['t_end_us']:.0f}] {'' if not mk else mk}")
