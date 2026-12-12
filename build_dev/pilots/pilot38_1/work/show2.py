from raceB import *
def f(d): return f"[{d['t_start_us']}-{d['t_end_us']}]"
for r in range(4):
    F,H=B(r,3); g=F[2]
    print(f"r{r} s3 flush3: div {f(g['D'])} cat {f(g['C'])} AR {f(g['A'])} CB {[(s,f(op)) for s,op in g['CB']]}")
    if 'blocks.4.attn.out_proj.weight' in g['K']: print('    keep out_proj.weight',f(g['K']['blocks.4.attn.out_proj.weight']))
    for q in ['blocks.3.fc2.weight','blocks.3.fc1.bias','blocks.3.fc1.weight']:
        print('    hook',q,H[q][1],f(H[q][0]))
print()
for r in range(4):
    F,H=B(r,5); g=F[5]
    print(f"r{r} s5 flush6: div {f(g['D'])} cat {f(g['C'])} AR {f(g['A'])} CB {[(s,f(op)) for s,op in g['CB']]}")
    for q in ['blocks.1.fc2.weight','blocks.1.fc1.bias']:
        print('    hook',q,H[q][1],f(H[q][0]))
    g7=F[6]; print('    flush7 div',f(g7['D']),'AR',f(g7['A']), 'keeps', {k:f(v) for k,v in g7['K'].items() if k in('blocks.1.fc2.weight',)})
for (r,k) in [(1,6),(2,2)]:
    F,H=B(r,k); g=F[5]
    print(f"r{r} s{k} flush6: div {f(g['D'])} cat {f(g['C'])} AR {f(g['A'])} CB {[(s,f(op)) for s,op in g['CB']]}")
    for q in ['blocks.1.fc2.weight','blocks.1.fc1.bias']:
        print('    hook',q,H[q][1],f(H[q][0]))
