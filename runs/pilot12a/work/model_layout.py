# parameter list, partitions, hook order
HID=(768,1280,512,1536,1024,640)
D=256
def params():
    ps=[("pos",32*D),("out_bias",4096),("tok.weight",4096*D)]
    for b,h in enumerate(HID):
        p=f"blocks.{b}."
        ps+= [(p+"ln1.weight",D),(p+"ln1.bias",D),(p+"attn.in_proj_weight",3*D*D),(p+"attn.in_proj_bias",3*D),
              (p+"attn.out_proj.weight",D*D),(p+"attn.out_proj.bias",D),(p+"ln2.weight",D),(p+"ln2.bias",D),
              (p+"fc1.weight",h*D),(p+"fc1.bias",h),(p+"fc2.weight",D*h),(p+"fc2.bias",D)]
    ps+=[("ln_f.weight",D),("ln_f.bias",D)]
    return ps
def hook_order():
    o=["out_bias","ln_f.weight","ln_f.bias"]
    for b in range(5,-1,-1):
        p=f"blocks.{b}."
        o+=[p+x for x in ["fc2.bias","fc2.weight","fc1.bias","fc1.weight","ln2.weight","ln2.bias",
             "attn.out_proj.bias","attn.out_proj.weight","attn.in_proj_bias","attn.in_proj_weight","ln1.weight","ln1.bias"]]
    o+=["pos","tok.weight"]
    return o
PS=params()
SIZE=dict(PS)
TOTAL=sum(n for _,n in PS)
W=4
ALIGN=8
pad=(-TOTAL)%ALIGN
FLAT=TOTAL+pad
PSIZE=FLAT//W
OFF={}
c=0
for n,s in PS:
    OFF[n]=c; c+=s
def owners(name):
    a=OFF[name]; b=a+SIZE[name]
    res=[]
    for r in range(W):
        lo=max(a,r*PSIZE); hi=min(b,(r+1)*PSIZE)
        if lo<hi: res.append((r,lo-a,hi-a))
    return res
def rank_part(name, r):
    for rr,lo,hi in owners(name):
        if rr==r: return (lo,hi)
    return None
if __name__=="__main__":
    print("total",TOTAL,"pad",pad,"flat",FLAT,"psize",PSIZE)
    assert len(PS)==77
    for r in range(W):
        own=[n for n in hook_order() if rank_part(n,r)]
        print("rank",r,len(own))
        for n in own: print("   ",n,SIZE[n],rank_part(n,r), "SPLIT" if len(owners(n))>1 else "")
