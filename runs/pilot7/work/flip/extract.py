import json, sys
from parse import *

def load(r):
    return [json.loads(l) for l in open(f"../../app/trace/rank{r}.jsonl")]

def steps_of(r):
    recs=load(r)
    # find backward starts: nll_loss_backward on s7
    starts=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::nll_loss_backward']
    out=[]
    for si,st in enumerate(starts):
        # end: first sync_device after st
        en=next(i for i in range(st,len(recs)) if recs[i]['type']=='sync_device')
        seg=recs[st:en]
        # flush starts: event_record s7 followed by event_wait s20 same event
        flushes=[]; copies_groups=[[]]
        i=0
        cur=None
        while i<len(seg):
            x=seg[i]
            if x['type']=='event_record' and x['stream']==7 and i+1<len(seg) and seg[i+1]['type']=='event_wait' and seg[i+1]['stream']==20 and seg[i+1]['event']==x['event']:
                cur={'ops':[], 's20copies':[], 'ar':None,'div':None,'cat':None,'seq':x['seq']}
                flushes.append(cur); copies_groups.append([])
                i+=1; continue
            if x['type']=='op':
                if x['stream']==7 and x['name']=='aten::copy_':
                    copies_groups[-1].append(x)
                elif x['stream']==20:
                    if x['name']=='aten::div_': assert cur['div'] is None; cur['div']=x
                    elif x['name']=='aten::cat': assert cur['cat'] is None; cur['cat']=x
                    elif x['name']=='aten::copy_': cur['s20copies'].append(x)
                    else: raise Exception(x)
                elif x['stream']==16:
                    assert x['name']=='nccl::all_reduce' and cur['ar'] is None; cur['ar']=x
            i+=1
        out.append((st,en,flushes,copies_groups))
    return out

if __name__=="__main__":
    for r in range(4):
        sts=steps_of(r)
        print("rank",r,"backwards:",len(sts))
        for k,(st,en,fl,cg) in enumerate(sts):
            step=8-len(sts)+k
            print(f"  step {step}: flushes={len(fl)} copies per bucket={[len(c) for c in cg]} s20copies={[len(f['s20copies']) for f in fl]} cat={[f['cat'] is not None for f in fl]}")
