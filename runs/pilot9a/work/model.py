# parameter layout, push order, buckets, spans, ownership
W=4
blk=[('ln1.weight',256),('ln1.bias',256),('attn.in_proj_weight',196608),('attn.in_proj_bias',768),
     ('attn.out_proj.weight',65536),('attn.out_proj.bias',256),('ln2.weight',256),('ln2.bias',256),
     ('fc1.weight',262144),('fc1.bias',1024),('fc2.weight',262144),('fc2.bias',256)]
flat=[('pos',8192),('out_bias',4096),('tok.weight',1048576)]
for b in range(6):
    flat+= [(f'blocks.{b}.{n}',s) for n,s in blk]
flat+=[('ln_f.weight',256),('ln_f.bias',256)]
size=dict(flat)
start={}
c=0
for n,s in flat:
    start[n]=c; c+=s
TOTAL=c
assert TOTAL==5799936
P=TOTAL//W
# push order
order=['out_bias','ln_f.weight','ln_f.bias']
for b in range(5,-1,-1):
    for n in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias','attn.out_proj.bias','attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight','ln1.weight','ln1.bias']:
        order.append(f'blocks.{b}.{n}')
order+=['pos','tok.weight']
assert len(order)==77 and set(order)==set(size)
def owners(n):
    # list of (rank, owner_offset_within_param, count)
    s=start[n]; e=s+size[n]; res=[]
    for r in range(W):
        a=max(s,r*P); bb=min(e,(r+1)*P)
        if a<bb: res.append((r,a-s,bb-a))
    return res
CH=600000
buckets=[]; cur=[]; numel=0
for n in order:
    if numel+size[n]>CH and cur:
        buckets.append(cur); cur=[]; numel=0
    cur.append(n); numel+=size[n]
buckets.append(cur)
def layout(bk):
    off=0; lay=[]
    for n in bk:
        lay.append((n,off,size[n])); off+=size[n]
    return lay,off
def spans(bk):
    sp=[]; cur=0; prev=None
    for n in bk:
        for (r,o,cnt) in sorted(owners(n),key=lambda t:t[1]):
            if r==prev:
                pr,po,pc=sp[-1]; sp[-1]=(pr,po,pc+cnt)
            else:
                sp.append((r,cur,cnt))
            cur+=cnt; prev=r
    return sp
if __name__=='__main__':
    for i,bk in enumerate(buckets):
        lay,n=layout(bk)
        sp=spans(bk)
        print(f"B{i+1}: {len(bk)} params numel={n} cat={len(sp)>1}")
        for (nm,o,s) in lay: print(f"    {nm:32s} off={o:7d} n={s:7d} owners={owners(nm)}")
        print("   spans:",sp)
        for r in range(W):
            own=[nm for nm in bk if any(x[0]==r for x in owners(nm))]
            ncb=sum(1 for s_ in sp if s_[0]==r) if len(sp)>1 else 0
            print(f"   rank{r}: s20 copies expected = {ncb}+{len(own)} = {ncb+len(own)}")
