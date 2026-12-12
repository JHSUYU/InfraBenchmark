# parameter layout and bucket simulation
W=4
def params():
    P=[('pos',32*256),('out_bias',4096),('tok.weight',4096*256)]
    for b in range(6):
        p=f'blocks.{b}.'
        P+= [(p+'ln1.weight',256),(p+'ln1.bias',256),(p+'attn.in_proj_weight',768*256),(p+'attn.in_proj_bias',768),
             (p+'attn.out_proj.weight',256*256),(p+'attn.out_proj.bias',256),(p+'ln2.weight',256),(p+'ln2.bias',256),
             (p+'fc1.weight',1024*256),(p+'fc1.bias',1024),(p+'fc2.weight',256*1024),(p+'fc2.bias',256)]
    P+=[('ln_f.weight',256),('ln_f.bias',256)]
    return P
P=params()
assert len(P)==77
size=dict(P)
start={}; c=0
for n,s in P: start[n]=c; c+=s
TOTAL=c
assert TOTAL==5799936
PS=TOTAL//W
def owners(n):
    a=start[n]; e=a+size[n]
    return [r for r in range(W) if a < (r+1)*PS and e > r*PS]
def owned_range(n,r):
    a=start[n]; e=a+size[n]
    lo=max(a,r*PS); hi=min(e,(r+1)*PS)
    return (lo-a, hi-a) if lo<hi else None
def bwd_order():
    o=['out_bias','ln_f.weight','ln_f.bias']
    for b in range(5,-1,-1):
        p=f'blocks.{b}.'
        o+=[p+'fc2.bias',p+'fc2.weight',p+'fc1.bias',p+'fc1.weight',p+'ln2.weight',p+'ln2.bias',
            p+'attn.out_proj.bias',p+'attn.out_proj.weight',p+'attn.in_proj_bias',p+'attn.in_proj_weight',
            p+'ln1.weight',p+'ln1.bias']
    o+=['pos','tok.weight']
    assert sorted(o)==sorted(size)
    return o
CHUNK=600000
def buckets():
    B=[]; cur=[]; n=0; over=None
    for p in bwd_order():
        if n+size[p]>CHUNK and (cur or over):
            B.append((cur,over)); cur=[]; n=0; over=None
        if size[p]>CHUNK: over=p
        else: cur.append(p)
        n+=size[p]
    B.append((cur,over))
    return B
def spans(plist):
    # dest spans as in sync_flat_grads
    ds=[]; cs=0; prev=-1
    for p in plist:
        offs=sorted([(r, (max(start[p], r*PS)-start[p]) ) for r in owners(p)], key=lambda t:t[1])
        for i,(r,o) in enumerate(offs):
            num = size[p]-o if i==len(offs)-1 else offs[i+1][1]-o
            if r==prev:
                a,b0,c0=ds[-1]; ds[-1]=(a,b0,c0+num)
            else: ds.append((r,cs,num))
            cs+=num; prev=r
    return ds
if __name__=='__main__':
    for i,(pl,ov) in enumerate(buckets()):
        if ov: print(i,'OVERSIZE',ov,owners(ov)); continue
        off=0
        print(f'B{i}: n={sum(size[p] for p in pl)} spans={spans(pl)}')
        for p in pl:
            print(f'    {p:32s} buf[{off},{off+size[p]}) owners={owners(p)}')
            off+=size[p]
