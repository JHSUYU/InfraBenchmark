from analyze import *
def iv(rank,s):
    r=R[rank].recs[s]; return (r['t_start_us'],r['t_end_us'])
qs=[(3,4,'blocks.3.fc1.weight'),(3,4,'blocks.3.attn.out_proj.weight'),(1,3,'blocks.3.fc1.weight'),(2,4,'blocks.3.attn.out_proj.weight'),(1,3,'blocks.1.ln2.weight'),(3,5,'blocks.3.fc1.weight')]
qs+=[(r,4,'blocks.3.attn.out_proj.weight') for r in range(4)]+[(r,7,'blocks.2.attn.in_proj_bias') for r in range(4)]+[(r,2,'blocks.1.attn.in_proj_bias') for r in range(4)]+[(r,3,'blocks.1.attn.out_proj.weight') for r in range(4)]
for rank,step,t in qs:
    rk=R[rank]; B=rk.bops[step]; k=where(t); d=B[k]
    wT=d['W'][t]; rd=d['READ']
    print('==',rank,step,t,'W_T',iv(rank,wT),'READ',iv(rank,rd), 'K' , iv(rank,d['K'][t]) if t in d['K'] else '')
    lo,hi=d['lay'][t]
    if k>0:
        p=B[k-1]
        L=[('DIV',(0,p['n']),p['DIV'])]+([('AR',(0,p['n']),p['AR'])] if not p['cat'] else [])+[('CB',rg,s) for rg,s in p['CB']]
        for nm,(x,y),s in L:
            if max(x,lo)<min(y,hi):
                print('   prev',nm,(x,y),iv(rank,s),rk.rel(s,wT))
    nx=B[k+1]
    for q,s in nx['W'].items():
        x,y=nx['lay'][q]
        if max(x,lo)<min(y,hi):
            print('   next W',q,(x,y),iv(rank,s),'vsREAD',rk.rel(s,rd), 'vsRW/K', [rk.rel((d['AR'] if not d['cat'] else [c for rg,c in d['CB'] if rg[0]<=lo<rg[1]][0]) if (not d['cat'] or d['CB']) else s, s)] if t in d['K'] else '', rk.rel(s,d['K'][t]) if t in d['K'] else '')
