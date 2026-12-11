dim=256; hidden=(768,1280,512,1536,1024,640); vocab=4096; ctx=32
params=[('pos',ctx*dim),('out_bias',vocab),('tok.weight',vocab*dim)]
for b,h in enumerate(hidden):
    p=f'blocks.{b}.'
    params+= [(p+'ln1.weight',dim),(p+'ln1.bias',dim),(p+'attn.in_proj_weight',3*dim*dim),(p+'attn.in_proj_bias',3*dim),
              (p+'attn.out_proj.weight',dim*dim),(p+'attn.out_proj.bias',dim),(p+'ln2.weight',dim),(p+'ln2.bias',dim),
              (p+'fc1.weight',h*dim),(p+'fc1.bias',h),(p+'fc2.weight',dim*h),(p+'fc2.bias',dim)]
params+=[('ln_f.weight',dim),('ln_f.bias',dim)]
total=sum(n for _,n in params)
W=4
align=2*W
pad=(align-total%align)%align
flat=total+pad
P=flat//W
off={}
cur=0
for name,n in params:
    off[name]=(cur,n); cur+=n
def owners(name):
    s,n=off[name]; e=s+n
    res=[]
    for r in range(W):
        a,b=r*P,(r+1)*P
        lo,hi=max(s,a),min(e,b)
        if lo<hi: res.append((r,lo-s,hi-s))
    return res
if __name__=='__main__':
    print(len(params),total,pad,P)
    for name,n in params:
        print(f"{name:32s} {n:8d} {off[name][0]:8d} {owners(name)}")
