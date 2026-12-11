D=256; V=4096; C=32
def block(i):
    p=f'blocks.{i}.'
    return [(p+'ln1.weight',D),(p+'ln1.bias',D),(p+'attn.in_proj_weight',3*D*D),(p+'attn.in_proj_bias',3*D),
            (p+'attn.out_proj.weight',D*D),(p+'attn.out_proj.bias',D),(p+'ln2.weight',D),(p+'ln2.bias',D),
            (p+'fc1.weight',4*D*D),(p+'fc1.bias',4*D),(p+'fc2.weight',4*D*D),(p+'fc2.bias',D)]
PARAMS=[('pos',C*D),('out_bias',V),('tok.weight',V*D)]
for i in range(6): PARAMS+=block(i)
PARAMS+=[('ln_f.weight',D),('ln_f.bias',D)]
SIZE=dict(PARAMS)
TOTAL=sum(s for _,s in PARAMS)
W=4
PS=TOTAL//W
OFF={}
o=0
for n,s in PARAMS:
    OFF[n]=o; o+=s
def owned(rank):
    """list of (name, source_offset, num_elements) in flat order"""
    st,en=rank*PS,(rank+1)*PS
    out=[]
    for n,s in PARAMS:
        a,b=OFF[n],OFF[n]+s
        lo,hi=max(a,st),min(b,en)
        if lo<hi: out.append((n,lo-a,hi-lo))
    return out
if __name__=='__main__':
    print(len(PARAMS),TOTAL,PS)
    for r in range(W):
        ow=owned(r)
        print(r,len(ow),[(n,so,ne) for n,so,ne in ow if so>0 or ne<SIZE[n]], ow[0][0], ow[-1][0])
