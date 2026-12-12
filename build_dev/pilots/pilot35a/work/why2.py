import sys, copy; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from branch import P, INITS, ev_of, step_bounds, run_events, FB
def show(pool):
    out=[]
    for si,seg in enumerate(pool.segs):
        base=seg[0].addr
        out.append(f' S{si}:'+' '.join(f"[{round((b.addr-base)/FB,2)}:{b.state[0]}{'' if b.size==FB else '/'+str(round(b.size/FB,2))}{(':'+b.name.split('#')[0].replace('blocks.','b').replace('.weight','').replace('attn.in_proj','W').replace('_s','s')[-11:]) if b.name else ''}]" for b in seg))
    return '\n'.join(out)
r,s,p=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
L,ev=ev_of(r); b=step_bounds(ev)
pool=P(INITS['A']); run_events(pool,ev[:b[s]],[])
on=False
def dec(x): return x
for t,k,name,size,info in ev[b[s]:b[s+1]]:
    if k=='alloc':
        pool.malloc(name,size,info.get('win',(t,t)),t,dec)
    elif k=='free':
        if info.get('bug') and info['param']==p: on=True; rd=info['reader']; print('READ at',rd['t_start_us'])
        pool.free(name)
    elif k=='dfree': pool.dfree(name,info['ready'])
    if on:
        w=info.get('writer') if k=='alloc' else None
        print(int(t),k,name.split('#')[0],('w[%d]'%w['t_start_us']) if w else '')
        print(show(pool))
        if w and w['t_start_us']>rd['t_end_us']: break
        if k=='alloc' and t>rd['t_end_us']: break
