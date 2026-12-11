import json, sys
from collections import OrderedDict

# ---------- model layout ----------
def block_params(b):
    p=f"blocks.{b}."
    return [(p+"ln1.weight",256),(p+"ln1.bias",256),(p+"attn.in_proj_weight",196608),(p+"attn.in_proj_bias",768),
            (p+"attn.out_proj.weight",65536),(p+"attn.out_proj.bias",256),(p+"ln2.weight",256),(p+"ln2.bias",256),
            (p+"fc1.weight",262144),(p+"fc1.bias",1024),(p+"fc2.weight",262144),(p+"fc2.bias",256)]
PARAMS=[("pos",8192),("out_bias",4096),("tok.weight",1048576)]
for b in range(6): PARAMS+=block_params(b)
PARAMS+=[("ln_f.weight",256),("ln_f.bias",256)]
assert len(PARAMS)==77
NUMEL=dict(PARAMS)
FLAT={}
o=0
for n,k in PARAMS: FLAT[n]=(o,o+k); o+=k
TOTAL=o; assert TOTAL==5799936
PART=TOTAL//4
def owners_of_flat(a,b):
    """list of (partition, flat_lo, flat_hi) pieces"""
    res=[]
    for p in range(4):
        lo=max(a,p*PART); hi=min(b,(p+1)*PART)
        if lo<hi: res.append((p,lo,hi))
    return res
def owned_by_rank(name,r):
    a,b=FLAT[name]
    # split_params_by_owner: start in partition r, or straddles start of r
    s,e=r*PART,(r+1)*PART
    return (s<=a<e) or (a<s<b)

LN_ORDER=("bias","weight")  # assumption, can be flipped
def ln(prefix):
    return [prefix+"."+LN_ORDER[0], prefix+"."+LN_ORDER[1]]
# gradient-ready order
ORDER=["out_bias"]+ln("ln_f")
for b in range(5,-1,-1):
    p=f"blocks.{b}."
    ORDER+=[p+"fc2.bias",p+"fc2.weight",p+"fc1.bias",p+"fc1.weight"]+ln(p+"ln2")+[p+"attn.out_proj.bias",p+"attn.out_proj.weight",p+"attn.in_proj_bias",p+"attn.in_proj_weight"]+ln(p+"ln1")
ORDER+=["pos","tok.weight"]
assert len(ORDER)==77 and set(ORDER)==set(NUMEL)
CHUNK=600000
def buckets():
    bks=[];cur=[];n=0
    for name in ORDER:
        k=NUMEL[name]
        if n+k>CHUNK:
            bks.append(cur);cur=[];n=0
        cur.append(name); n+=k
    bks.append(cur)
    return bks
BUCKETS=buckets()

def bucket_layout(bk):
    lay=OrderedDict(); off=0
    for name in bk:
        lay[name]=(off,off+NUMEL[name]); off+=NUMEL[name]
    return lay,off

def spans(bk):
    """dest spans: list of (partition, lo, hi) in bucket offsets"""
    lay,_=bucket_layout(bk)
    sp=[]
    for name in bk:
        a,b=FLAT[name]; lo,hi=lay[name]
        for (p,fa,fb) in owners_of_flat(a,b):
            s=(p,lo+(fa-a),lo+(fb-a))
            if sp and sp[-1][0]==p and sp[-1][2]==s[1]:
                sp[-1]=(p,sp[-1][1],s[2])
            else: sp.append(s)
    return sp

if __name__=="__main__":
    for i,bk in enumerate(BUCKETS):
        lay,n=bucket_layout(bk)
        print(f"B{i+1} n={n} spans={spans(bk)}")
        for name,(lo,hi) in lay.items():
            print(f"    {name:32s} [{lo},{hi}) owners={[p for p,_,_ in owners_of_flat(*FLAT[name])]} ownedby={[r for r in range(4) if owned_by_rank(name,r)]}")
