from params import params, size, owners, owned, part, PS
CHUNK=600000
def bwd_order():
    o=['out_bias','ln_f.weight','ln_f.bias']
    for b in range(5,-1,-1):
        p='blocks.%d.'%b
        o+=[p+x for x in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias',
                          'attn.out_proj.bias','attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight',
                          'ln1.weight','ln1.bias']]
    o+=['pos','tok.weight']
    assert sorted(o)==sorted(size)
    return o
def flushes():
    fl=[];cur=[];n=0;over=False
    for nm in bwd_order():
        s=size[nm]
        if n+s>CHUNK and cur:
            fl.append(cur);cur=[];n=0
        cur.append(nm);n+=s
    fl.append(cur)
    return fl
def prefetch_list(r):
    budget=CHUNK;out=[]
    for nm in reversed(owned(r)):
        if size[nm]>budget: break
        budget-=size[nm];out.append(nm)
    return out
if __name__=='__main__':
    for i,f in enumerate(flushes()):
        print(i,sum(size[x] for x in f),[(x,size[x]) for x in f])
        for r in range(4):
            print('    rank',r,[x for x in f if r in owners(x)])
    for r in range(4): print('prefetch',r,prefetch_list(r))
