import json,sys
sys.path.insert(0,"/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/work")
from model import *
from tstruct import load, micro_segments
TR='/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/app/trace'
def owned_seq(rank):
    return [n for n in order if owned(rank,n)]
def get_pairs(rank):
    recs=load(rank)
    segs=micro_segments(recs)
    res=[]
    seq_owned=owned_seq(rank)
    for m,(a,b) in enumerate(segs):
        h2d=[x for x in recs[a:b] if x['type']=='op' and x['stream']==24 and x['kernels']==['Memcpy HtoD']]
        add=[x for x in recs[a:b] if x['type']=='op' and x['stream']==20 and x['name']=='aten::add_']
        d2h=[x for x in recs[a:b] if x['type']=='op' and x['stream']==20 and x['kernels']==['Memcpy DtoH'] and x['name']=='aten::copy_']
        assert len(h2d)==len(add), (rank,m,len(h2d),len(add))
        if h2d: assert len(h2d)==len(seq_owned),(rank,m,len(h2d),len(seq_owned))
        res.append((h2d,add,d2h))
    return seq_owned,res
def status(rank,m,name,verbose=False):
    seq_owned,res=get_pairs(rank)
    h2d,add,_=res[m]
    lo,hi=owned(rank,name)
    if not h2d: return 'noacc',[]
    j=seq_owned.index(name)
    a=add[j]
    as_,ae=a['t_start_us'],a['t_end_us']
    # per element classes: break [lo,hi) by thresholds n_k
    notes=[]
    wrong_ranges=[];unk_ranges=[]
    for k in range(j+1,len(seq_owned)):
        nk=numel[seq_owned[k]]
        c=h2d[k]; cs,ce=c['t_start_us'],c['t_end_us']
        ov=(lo,min(hi,nk))
        if ov[0]>=ov[1]: continue
        if ce<as_: rel='BEFORE'; wrong_ranges.append(ov)
        elif cs>ae: rel='after'
        else: rel='OVERLAP'; unk_ranges.append(ov)
        notes.append((seq_owned[k],nk,cs,ce,rel,ov))
    if wrong_ranges: st='wrong'
    elif unk_ranges: st='unknown'
    else: st='correct'
    if verbose:
        print(f'rank {rank} micro {m} {name} owned [{lo},{hi}) add [{as_},{ae}] H2D own [{h2d[j]["t_start_us"]},{h2d[j]["t_end_us"]}] -> {st}')
        for nt in notes:
            if nt[4]!='after' or verbose>1: print('    ',nt)
    return st,notes
if __name__=='__main__':
    for r in range(4):
        seq_owned,res=get_pairs(r)
        print('rank',r,'owned',len(seq_owned))
