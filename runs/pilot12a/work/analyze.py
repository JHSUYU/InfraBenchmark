import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work')
from model_layout import *
from parse import *
from alloc import Allocator
RES={}   # (rank,step,micro,tensor) -> status of this micro's add for rank part, plus details
def run(r,verbose=False):
    L=load(r); segs=micro_segments(L); own=owned_order(r)
    A=Allocator(); held=None
    out={}
    for si,seg in enumerate(segs):
        step,micro=divmod(si,3)
        cps,ads=accum_pairs(seg)
        if not cps: continue
        assert len(cps)==len(ads)==len(own)
        blocks=[]
        for k,n in enumerate(own):
            b=A.malloc(SIZE[n]*4,tag=(si,n))
            blocks.append((b.seg,b.addr,SIZE[n]*4))
            if held is not None: A.freeb(held)
            held=b
        zero = (si==0)
        for i,n in enumerate(own):
            seg_i,addr_i,nb=blocks[i]
            lo,hi=rank_part(n,r)
            rlo,rhi=addr_i+lo*4,addr_i+hi*4
            add=ads[i]
            worst='correct'; det=[]
            for k in range(i+1,len(own)):
                sk,ak,nk=blocks[k]
                olo,ohi=max(rlo,ak),min(rhi,ak+nk)
                if olo>=ohi: continue
                c=cps[k]
                if c['t_end_us']<add['t_start_us']: st='before'
                elif c['t_start_us']>add['t_end_us']: st='after'
                else: st='overlap'
                det.append((own[k],(olo-addr_i)//4,(ohi-addr_i)//4,st,c['t_start_us'],c['t_end_us']))
                if st=='before' and not zero: worst='wrong'
                elif st=='overlap' and not zero and worst!='wrong': worst='unknown'
            out[(step,micro,n)]=(worst,det,(add['t_start_us'],add['t_end_us']))
            if verbose and det:
                print(f"r{r} s{step}m{micro} {n:28s} add[{add['t_start_us']:.0f},{add['t_end_us']:.0f}] -> {worst}")
                for d in det: print("        ",d)
    return out,A
if __name__=="__main__":
    for r in range(4):
        out,A=run(r,verbose=('-v' in sys.argv))
        print("rank",r,"ties",A.ties[:5], len(A.ties))
