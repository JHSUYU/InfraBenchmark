# parameter layout, ownership and backward hook order
V,D,L,C=4096,256,6,32
def block_params(b):
    p=f'blocks.{b}.'
    return [(p+'ln1.weight',D),(p+'ln1.bias',D),(p+'attn.in_proj_weight',3*D*D),(p+'attn.in_proj_bias',3*D),
            (p+'attn.out_proj.weight',D*D),(p+'attn.out_proj.bias',D),(p+'ln2.weight',D),(p+'ln2.bias',D),
            (p+'fc1.weight',4*D*D),(p+'fc1.bias',4*D),(p+'fc2.weight',4*D*D),(p+'fc2.bias',D)]
# named_parameters(): root's own params first (pos, out_bias), then submodules (tok, blocks, ln_f)
params=[('pos',C*D),('out_bias',V),('tok.weight',V*D)]
for b in range(L): params+=block_params(b)
params+=[('ln_f.weight',D),('ln_f.bias',D)]
numel={n:k for n,k in params}
off={}; o=0
for n,k in params: off[n]=o; o+=k
TOTAL=o; W=4; PS=TOTAL//W
assert TOTAL%8==0
def owned(rank,name):
    s,e=off[name],off[name]+numel[name]
    lo,hi=max(s,rank*PS),min(e,(rank+1)*PS)
    if lo<hi: return (lo-s,hi-s)
    return None
# backward hook order
def block_bw(b):
    p=f'blocks.{b}.'
    return [p+x for x in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias',
            'attn.out_proj.bias','attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight','ln1.weight','ln1.bias']]
order=['out_bias','ln_f.weight','ln_f.bias']
for b in reversed(range(L)): order+=block_bw(b)
order+=['pos','tok.weight']
assert sorted(order)==sorted(numel)
CHUNK=600000
def buckets():
    out=[];cur=[];q=0
    for n in order:
        k=numel[n]
        if q+k>CHUNK:
            out.append(cur); cur=[]; q=0
        cur.append(n); q+=k
    out.append(cur)
    return out
if __name__=='__main__':
    print('total',TOTAL,'PS',PS)
    for bi,b in enumerate(buckets()):
        print('bucket',bi,len(b),sum(numel[n] for n in b))
        for n in b:
            ow=[(r,owned(r,n)) for r in range(W) if owned(r,n)]
            print('   ',n,numel[n],ow)
