# parameter layout, owners, grad-ready order, buckets
V,D,L,C=4096,256,6,32
params=[('pos',C*D),('out_bias',V),('tok.weight',V*D)]
for b in range(L):
    p=f'blocks.{b}.'
    params+= [(p+'ln1.weight',D),(p+'ln1.bias',D),(p+'attn.in_proj_weight',3*D*D),(p+'attn.in_proj_bias',3*D),
              (p+'attn.out_proj.weight',D*D),(p+'attn.out_proj.bias',D),(p+'ln2.weight',D),(p+'ln2.bias',D),
              (p+'fc1.weight',4*D*D),(p+'fc1.bias',4*D),(p+'fc2.weight',4*D*D),(p+'fc2.bias',D)]
params+=[('ln_f.weight',D),('ln_f.bias',D)]
numel=dict(params)
off={};o=0
for n,k in params: off[n]=o;o+=k
TOT=o
PS=TOT//4
def owners(n):
    a,b=off[n],off[n]+numel[n]
    return [r for r in range(4) if a< (r+1)*PS and b> r*PS]
# grad ready order
order=['out_bias','ln_f.weight','ln_f.bias']
for b in reversed(range(L)):
    p=f'blocks.{b}.'
    order+=[p+'fc2.bias',p+'fc2.weight',p+'fc1.bias',p+'fc1.weight',p+'ln2.weight',p+'ln2.bias',
            p+'attn.out_proj.bias',p+'attn.out_proj.weight',p+'attn.in_proj_bias',p+'attn.in_proj_weight',p+'ln1.weight',p+'ln1.bias']
order+=['pos','tok.weight']
assert sorted(order)==sorted(numel)
CH=600000
buckets=[];cur=[];cn=0
for n in order:
    if cn+numel[n]>CH:
        buckets.append(cur);cur=[];cn=0
    cur.append(n);cn+=numel[n]
buckets.append(cur)
if __name__=='__main__':
    print('TOT',TOT,'PS',PS)
    for n,k in params: print(f'{n:32s} {k:8d} off {off[n]:8d} owners {owners(n)}')
    for i,bk in enumerate(buckets):
        bo=0;print(f'--- bucket {i+1}: {len(bk)} params, {sum(numel[n] for n in bk)} elems')
        for n in bk:
            print(f'   {n:32s} [{bo:7d},{bo+numel[n]:7d}) owners {owners(n)}');bo+=numel[n]
