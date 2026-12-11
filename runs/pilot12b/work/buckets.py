from layout import params, off, owners
numel=dict(params)
def hook_order():
    o=['out_bias','ln_f.weight','ln_f.bias']
    for b in range(5,-1,-1):
        p=f'blocks.{b}.'
        o+=[p+x for x in ['fc2.bias','fc2.weight','fc1.bias','fc1.weight','ln2.weight','ln2.bias',
                          'attn.out_proj.bias','attn.out_proj.weight','attn.in_proj_bias','attn.in_proj_weight',
                          'ln1.weight','ln1.bias']]
    o+=['pos','tok.weight']
    return o
CH=600000
def buckets():
    res=[];cur=[];n=0
    for p in hook_order():
        if n+numel[p]>CH and cur:
            res.append(cur);cur=[];n=0
        cur.append(p);n+=numel[p]
    if cur: res.append(cur)
    return res
if __name__=='__main__':
    for i,b in enumerate(buckets()):
        print(i, sum(numel[p] for p in b))
        for r in range(4):
            own=[p for p in b if any(o[0]==r for o in owners(p))]
            # spans
            spans=[]
            for p in b:
                for (rr,a,e) in sorted(owners(p),key=lambda t:t[1]):
                    if spans and spans[-1][0]==rr: spans[-1][1]+=e-a
                    else: spans.append([rr,e-a])
            nmine=sum(1 for s in spans if s[0]==r)
            print(f"   r{r}: spans={len(spans)} mine={nmine} own={own}")
