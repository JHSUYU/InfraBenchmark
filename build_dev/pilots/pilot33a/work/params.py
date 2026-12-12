import math
V,D,H,C=1024,320,896,32
ps=[]
ps.append(('tok.weight',V*D))
ps.append(('pos',C*D))
for k in range(6):
    b=f'blocks.{k}.'
    ps.append((b+'ln1.weight',D)); ps.append((b+'ln1.bias',D))
    if k>0: ps.append((b+'sink',D))
    ps.append((b+'attn.in_proj_weight',3*D*D)); ps.append((b+'attn.in_proj_bias',3*D))
    ps.append((b+'attn.out_proj.weight',D*D)); ps.append((b+'attn.out_proj.bias',D))
    ps.append((b+'ln2.weight',D)); ps.append((b+'ln2.bias',D))
    ps.append((b+'fc1.weight',H*D)); ps.append((b+'fc1.bias',H))
    ps.append((b+'fc2.weight',D*H)); ps.append((b+'fc2.bias',D))
ps.append(('ln_f.weight',D)); ps.append(('ln_f.bias',D)); ps.append(('out_bias',V))
if __name__=='__main__':
    print(len(ps), sum(n for _,n in ps))
    part=sum(math.ceil(n/4) for _,n in ps)
    print('partition total',part, part*4, 'bytes', 'MB',part*4/2**20)
    for nm,n in ps:
        if n*4>2**20: print(nm,n,n*4)
