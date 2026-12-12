import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from alloc_sim import Pool, MiB
from events import build, FB
D=6262080
def go(r, init, t_from, t_to):
    L,ev=build(r)
    P=Pool(init)
    def show():
        out=[]
        for si,seg in enumerate(P.segs):
            base=seg[0].addr
            out.append(f' S{si}:'+' '.join(f"[{(b.addr-base)//FB if (b.addr-base)%FB==0 else round((b.addr-base)/FB,2)}:{b.state[0]}{'' if b.size==FB else '/'+str(round(b.size/FB,2))}{(':'+b.name.split('#')[0].replace('blocks.','b').replace('.weight','')[-14:]) if b.name else ''}]" for b in seg))
        return '\n'.join(out)
    for t,k,name,size,info in ev:
        if k=='alloc':
            rg=P.malloc(name,size,t)
            if name.startswith('F_s0_buf0') and 'F_init' in P.byname: P.free('F_init')
        elif k=='free': P.free(name)
        elif k=='dfree': P.dfree(name,info['ready'])
        if t_from<=t<=t_to:
            print(t,k,name, 'pending=',len(P.pending)); print(show())
if __name__=='__main__':
    init=[[(D,'alloc','D'),(D,'alloc','Mst'),(FB,'alloc','F_init'),(7300480,'alloc','GP')],[(20*MiB,'free',None)]]
    go(int(sys.argv[1]),init,float(sys.argv[2]),float(sys.argv[3]))
