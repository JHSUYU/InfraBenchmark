# parameter layout and chunk composition
D=256
def block_params(b):
    p=f'blocks.{b}.'
    return [(p+'ln1.weight',D),(p+'ln1.bias',D),(p+'attn.in_proj_weight',3*D*D),(p+'attn.in_proj_bias',3*D),
            (p+'attn.out_proj.weight',D*D),(p+'attn.out_proj.bias',D),(p+'ln2.weight',D),(p+'ln2.bias',D),
            (p+'fc1.weight',4*D*D),(p+'fc1.bias',4*D),(p+'fc2.weight',4*D*D),(p+'fc2.bias',D)]
# named_parameters order: own params of TinyLM first (pos, out_bias), then tok, blocks, ln_f
FWD=[('pos',32*D),('out_bias',4096),('tok.weight',4096*D)]
for b in range(6): FWD+=block_params(b)
FWD+=[('ln_f.weight',D),('ln_f.bias',D)]
SIZE=dict(FWD)
FLAT={}
off=0
for n,s in FWD:
    FLAT[n]=off; off+=s
TOTAL=off
assert TOTAL==5799936 and len(FWD)==77
WORLD=4
PART=TOTAL//WORLD
def owners(n):
    a=FLAT[n]; b=a+SIZE[n]
    res=[]
    for p in range(WORLD):
        lo=max(a,p*PART); hi=min(b,(p+1)*PART)
        if lo<hi: res.append((p,lo-a,hi-a))  # partition, start offset within param, end
    return res
# backward push order
def lin(b,name): return [(f'blocks.{b}.{name}.bias'),(f'blocks.{b}.{name}.weight')]
def push_order(ln_wb=('weight','bias'), lin_bw=('bias','weight')):
    order=['out_bias']+[f'ln_f.{x}' for x in ln_wb]
    for b in range(5,-1,-1):
        p=f'blocks.{b}.'
        order+=[p+'fc2.'+x for x in lin_bw]+[p+'fc1.'+x for x in lin_bw]+[p+'ln2.'+x for x in ln_wb]
        order+=[p+'attn.out_proj.'+x for x in lin_bw]+[p+'attn.in_proj_bias',p+'attn.in_proj_weight']+[p+'ln1.'+x for x in ln_wb]
    order+=['pos','tok.weight']
    assert len(order)==77 and set(order)==set(SIZE)
    return order
CHUNK=600000
def chunks(order):
    res=[]; cur=[]; n=0
    for p in order:
        if n+SIZE[p]>CHUNK and cur:
            res.append(cur); cur=[]; n=0
        cur.append(p); n+=SIZE[p]
    res.append(cur)
    return res
def chunk_layout(ch):
    # returns list of (param, buf_off, size), spans list of (partition, buf_start, buf_end)
    lay=[]; off=0; spans=[]
    for p in ch:
        lay.append((p,off,SIZE[p]))
        for (part,a,b) in owners(p):
            if spans and spans[-1][0]==part:
                spans[-1]=(part,spans[-1][1],off+b)
            else:
                spans.append((part,off+a,off+b))
        off+=SIZE[p]
    return lay,spans,off
if __name__=='__main__':
    print('PART',PART)
    for n,s in FWD:
        print(f'{n:32s} {FLAT[n]:8d} {s:8d} owners={owners(n)}')
    order=push_order()
    for i,ch in enumerate(chunks(order)):
        lay,spans,n=chunk_layout(ch)
        print('chunk',i+1,'n=',n,'params',len(ch),'spans',spans)
        for p,o,s in lay: print('    ',p,o,o+s)
