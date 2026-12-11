import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from parse import *

# ---- parameter layout ----
def lin(n,i,o): return [(f'{n}.weight',i*o),(f'{n}.bias',o)]
params=[('pos',32*256),('out_bias',4096),('tok.weight',4096*256)]
for b in range(6):
    p=f'blocks.{b}'
    params+= [(f'{p}.ln1.weight',256),(f'{p}.ln1.bias',256),(f'{p}.attn.in_proj_weight',768*256),(f'{p}.attn.in_proj_bias',768),
              (f'{p}.attn.out_proj.weight',256*256),(f'{p}.attn.out_proj.bias',256),(f'{p}.ln2.weight',256),(f'{p}.ln2.bias',256),
              (f'{p}.fc1.weight',1024*256),(f'{p}.fc1.bias',1024),(f'{p}.fc2.weight',256*1024),(f'{p}.fc2.bias',256)]
params+=[('ln_f.weight',256),('ln_f.bias',256)]
assert len(params)==77
size=dict(params)
flat={}
off=0
for n,s in params:
    flat[n]=off; off+=s
TOTAL=off
assert TOTAL==5799936
PART=TOTAL//4
def owners(n):
    """list of (partition, offset_in_param, numel)"""
    a=flat[n]; b=a+size[n]; res=[]
    for p in range(4):
        lo=max(a,p*PART); hi=min(b,(p+1)*PART)
        if lo<hi: res.append((p,lo-a,hi-lo))
    return res
# arrival order
arr=['out_bias','ln_f.weight','ln_f.bias']
for b in range(5,-1,-1):
    p=f'blocks.{b}'
    arr+=[f'{p}.fc2.bias',f'{p}.fc2.weight',f'{p}.fc1.bias',f'{p}.fc1.weight',f'{p}.ln2.weight',f'{p}.ln2.bias',
          f'{p}.attn.out_proj.bias',f'{p}.attn.out_proj.weight',f'{p}.attn.in_proj_bias',f'{p}.attn.in_proj_weight',
          f'{p}.ln1.weight',f'{p}.ln1.bias']
arr+=['pos','tok.weight']
assert sorted(arr)==sorted(size)
LIMIT=600000
buckets=[]; cur=[]; n=0
for name in arr:
    if n+size[name]>LIMIT and cur:
        buckets.append(cur); cur=[]; n=0
    cur.append(name); n+=size[name]
buckets.append(cur)
# layout per bucket: name -> (start,end) ; spans
layout=[]
for bk in buckets:
    d={}; o=0
    spans=[]
    for name in bk:
        d[name]=(o,o+size[name])
        for (p,po,pn) in owners(name):
            if spans and spans[-1][0]==p:
                spans[-1]=(p,spans[-1][1],spans[-1][2]+pn)
            else:
                spans.append((p,o+po,pn))
        o+=size[name]
    layout.append(dict(params=bk,pos=d,n=o,spans=spans))
if __name__=='__main__':
    for k,L in enumerate(layout):
        print('B%d n=%d nparams=%d spans=%s'%(k+1,L['n'],len(L['params']),[(p,s,s+m) for p,s,m in L['spans']]))
        for name in L['params']:
            print('    ',name,L['pos'][name],owners(name))
