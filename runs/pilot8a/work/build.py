import json
from model import *
from parse import load
import os
ORDER=push_order(tuple(os.environ.get("LNORD","weight,bias").split(",")))
CHUNKS=chunks(ORDER)
NAMES='ABCDEFGHIJ'
def build(r):
    recs=load(r)
    flush_idx=[k for k,d in enumerate(recs) if d['type']=='event_record' and d['stream']==7 and k+1<len(recs) and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==20]
    bwd_idx=[k for k,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::nll_loss_backward']
    out={}
    for si,b in enumerate(bwd_idx):
        st=2+si
        fl=[k for k in flush_idx if k>b][:10]
        end=[k for k,d in enumerate(recs) if k>fl[-1] and d['type']=='sync_device'][0]
        bounds=[b]+fl+[end]
        chs=[]
        for ci in range(10):
            c={'name':NAMES[ci],'params':CHUNKS[ci]}
            # pushes between bounds[ci] and bounds[ci+1] on s7 copies
            seg=range(bounds[ci],bounds[ci+1])
            # pushes for chunk ci are the s7 copies after previous flush's ops and before flush ci
            pc=[recs[k] for k in seg if recs[k]['type']=='op' and recs[k]['stream']==7 and recs[k]['name']=='aten::copy_' and recs[k]['kernels']==['Memcpy DtoD']]
            if ci==9: pc=[]
            assert len(pc)==(len(CHUNKS[ci]) if ci<9 else 0),(r,st,ci,len(pc))
            off=0;P=[]
            for n,op in zip(CHUNKS[ci],pc):
                P.append({'param':n,'off':off,'n':NUMEL[n],'op':op}); off+=NUMEL[n]
            c['P']=P; c['N']=off if ci<9 else NUMEL['tok.weight']
            # flush ops: from bounds[ci+1] (flush idx) to the next flush idx / end ; s20 and s16 ops and events
            f=bounds[ci+1]
            nxt=bounds[ci+2] if ci+2<len(bounds) else len(recs)
            fo=[recs[k] for k in range(f,nxt)]
            c['flush_rec']=[d for d in fo if not (d['type']=='op' and d['stream']==7)]
            ops20=[d for d in fo if d['type']=='op' and d['stream']==20]
            ar=[d for d in fo if d['type']=='op' and d['stream']==16]
            c['D']=ops20[0]; assert ops20[0]['name']=='aten::div_'
            rest=ops20[1:]
            if rest and rest[0]['name']=='aten::cat':
                c['C']=rest[0]; rest=rest[1:]
            else: c['C']=None
            c['AR']=ar[0]
            sp=spans(CHUNKS[ci]) if ci<9 else [[0,0,NUMEL['tok.weight'],[('tok.weight',0,NUMEL['tok.weight'])]]]
            c['spans']=sp
            multi=len(sp)>1
            assert multi==(c['C'] is not None),(r,st,ci)
            Bs=[s for s in sp if s[0]==r] if multi else []
            Ks=[n for n in CHUNKS[ci] if r in owners(n)]
            assert len(rest)==len(Bs)+len(Ks),(r,st,ci,len(rest),len(Bs),len(Ks))
            c['B']=list(zip(Bs,rest[:len(Bs)]))
            # K: param offset within chunk
            poff={p['param']:p['off'] for p in P} if ci<9 else {'tok.weight':0}
            c['K']=[(n,poff[n],op) for n,op in zip(Ks,rest[len(Bs):])]
            c['flush_host_start']=recs[f]['t_us']
            # host end of flush: last record in fo that is not a s7 op
            chs.append(c)
        out[st]=chs
    return recs,out
if __name__=='__main__':
    for r in range(4):
        recs,out=build(r)
        print('rank',r,'ok')
