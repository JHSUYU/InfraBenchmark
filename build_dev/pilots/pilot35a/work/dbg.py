import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim2 import Pool2, events, MiB
from events import FB
D=6262080
realA=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
def show(P):
    out=[]
    for si,seg in enumerate(P.segs):
        base=seg[0].addr
        out.append(f' S{si}:'+' '.join(f"[{round((b.addr-base)/FB,2)}:{b.state[0]}{'' if b.size==FB else '/'+str(round(b.size/FB,2))}{(':'+b.name.split('#')[0].replace('blocks.','b').replace('.weight','')[-12:]) if b.name else ''}{'' if b.ready is None or b.state!='p' else '@'+str(int(b.ready))}]" for b in seg))
    return '\n'.join(out)
def go(r,t0,t1,init=realA,rd=0.0,nl=False):
    L,ev=events(r)
    P=Pool2(init,nl,rd)
    for t,k,name,size,info in ev:
        if k=='alloc':
            if t0<=t<=t1:
                pend=[(b.name,b.ready) for b in P.pending]
            P.malloc(name,size,t)
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free': P.free(name)
        elif k=='dfree': P.dfree(name,info['ready'])
        if t0<=t<=t1:
            print(int(t),k,name.split('#')[0], info.get('ready',''))
            print(show(P))
go(int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),rd=float(sys.argv[4]) if len(sys.argv)>4 else 0.0)
