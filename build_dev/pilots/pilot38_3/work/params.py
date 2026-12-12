# parameter list of TinyLM in named_parameters order, with partitions
hidden=(768,1280,512,1536,1024,640)
D=256;V=4096;C=32
params=[('pos',C*D),('out_bias',V),('tok.weight',V*D)]
for b,h in enumerate(hidden):
    p='blocks.%d.'%b
    params+= [(p+'ln1.weight',D),(p+'ln1.bias',D),(p+'attn.in_proj_weight',3*D*D),(p+'attn.in_proj_bias',3*D),
              (p+'attn.out_proj.weight',D*D),(p+'attn.out_proj.bias',D),(p+'ln2.weight',D),(p+'ln2.bias',D),
              (p+'fc1.weight',h*D),(p+'fc1.bias',h),(p+'fc2.weight',D*h),(p+'fc2.bias',D)]
params+=[('ln_f.weight',D),('ln_f.bias',D)]
total=sum(n for _,n in params)
W=4
PS=total//W
assert total%8==0
offs={}
cur=0
for name,n in params:
    offs[name]=(cur,cur+n); cur+=n
def owners(name):
    a,b=offs[name]
    return [r for r in range(W) if a<(r+1)*PS and b>r*PS]
def owned(r):
    return [name for name,n in params if r in owners(name)]
def part(r,name):
    a,b=offs[name]; lo=max(a,r*PS); hi=min(b,(r+1)*PS)
    return lo-a,hi-a
size=dict(params)
if __name__=='__main__':
    print('total',total,'PS',PS,len(params))
    for r in range(W):
        o=owned(r)
        print(r,len(o))
        for nm in o: print('   ',nm,size[nm],part(r,nm))
