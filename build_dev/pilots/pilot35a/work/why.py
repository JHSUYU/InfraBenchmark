import sys, itertools; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from flip import Pool3, realA, events, FB, THR
def show(P):
    out=[]
    for si,seg in enumerate(P.segs):
        base=seg[0].addr
        out.append(f' S{si}:'+' '.join(f"[{round((b.addr-base)/FB,2)}:{b.state[0]}{'' if b.size==FB else '/'+str(round(b.size/FB,2))}{(':'+b.name.split('#')[0].replace('blocks.','b').replace('.weight','').replace('attn.in_proj','W')[-12:]) if b.name else ''}{(':'+b.nm.replace('blocks.','b').replace('attn.in_proj_weight','W')[-12:]) if b.state=='pending' else ''}]" for b in seg))
    return '\n'.join(out)
def go(r,s,p,override=frozenset()):
    L,ev=events(r)
    P=Pool3(realA,override)
    on=False
    for t,k,name,size,info in ev:
        if k=='alloc':
            P.cur=name.split('#')[0]
            P.malloc(name,size,t)
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free': P.free(name)
        elif k=='dfree': P.dfree(name,info['ready'])
        if k=='free' and info.get('bug') and info['step']==s and info['param']==p: on=True; rd=info['reader']; print('READ',rd['t_start_us'])
        if on:
            w=info.get('writer') if k=='alloc' else None
            print(int(t),k,name.split('#')[0],('writer[%d,%d]'%(w['t_start_us'],w['t_end_us'])) if w else '', 'ready=%d'%info['ready'] if k=='dfree' else '')
            print(show(P))
            if t>rd['t_end_us'] or (w and w['t_start_us']>rd['t_end_us']): break
r,s=int(sys.argv[1]),int(sys.argv[2]); p=sys.argv[3]
go(r,s,p)
