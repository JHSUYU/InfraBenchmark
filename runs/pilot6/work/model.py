# parameter layout, gradient-ready order, buckets, spans
CHUNK=600000
blk_params=[('ln1.weight',256),('ln1.bias',256),('attn.in_proj_weight',196608),('attn.in_proj_bias',768),
            ('attn.out_proj.weight',65536),('attn.out_proj.bias',256),('ln2.weight',256),('ln2.bias',256),
            ('fc1.weight',262144),('fc1.bias',1024),('fc2.weight',262144),('fc2.bias',256)]
# named_parameters order: TinyLM's own params (pos, out_bias) first, then children
flat=[('pos',32*256),('out_bias',4096),('tok.weight',4096*256)]
for b in range(6):
    for n,s in blk_params: flat.append(('blocks.%d.%s'%(b,n),s))
flat+= [('ln_f.weight',256),('ln_f.bias',256)]
size=dict(flat)
off={}; o=0
for n,s in flat: off[n]=o; o+=s
TOTAL=o
assert TOTAL==5799936
W=4
PS=TOTAL//W
def owners(n):
    a=off[n]; b=a+size[n]
    res=[]
    for p in range(W):
        lo,hi=p*PS,(p+1)*PS
        if max(a,lo)<min(b,hi): res.append((p,max(a,lo)-a,min(b,hi)-a))
    return res
# grad ready order
order=['out_bias','ln_f.weight','ln_f.bias']
for b in range(5,-1,-1):
    for n in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias','attn.out_proj.bias',
              'attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight','ln1.weight','ln1.bias']:
        order.append('blocks.%d.%s'%(b,n))
order+=['pos','tok.weight']
assert sorted(order)==sorted(size)
# buckets
buckets=[]; cur=[]; numel=0
for n in order:
    if numel+size[n]>CHUNK and cur:
        buckets.append(cur); cur=[]; numel=0
    cur.append(n); numel+=size[n]
buckets.append(cur)
def layout(bk):
    res={}; o=0
    for n in bk: res[n]=(o,o+size[n]); o+=size[n]
    return res,o
def spans(bk):
    sp=[]; cur=0; prev=-1
    for n in bk:
        ows=sorted(owners(n),key=lambda t:t[1])
        for i,(p,a,b) in enumerate(ows):
            num=b-a
            if p==prev: sp[-1]=(sp[-1][0],sp[-1][1],sp[-1][2]+num)
            else: sp.append((p,cur,num))
            cur+=num; prev=p
    return sp
def owned_params(bk,rank):
    return [n for n in bk if any(p==rank for p,_,_ in owners(n))]
if __name__=='__main__':
    for i,bk in enumerate(buckets):
        lay,n=layout(bk)
        print(chr(65+i),n,len(bk),'spans',spans(bk))
        for r in range(4): print('   rank',r,'owned',len(owned_params(bk,r)),'cb',sum(1 for s in spans(bk) if s[0]==r) if len(spans(bk))>1 else 0)
        for p in bk: print('     ',p,lay[p],owners(p))
