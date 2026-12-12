import json, sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from layout import *
S7,S20,S16=7,20,16
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/app/trace/rank{r}.jsonl')]
def segment(r):
    recs=load(r)
    # step boundaries: aten::embedding on s7 starts forward of a new step
    steps=[]; cur=[]
    for x in recs:
        if x['type']=='op' and x['name']=='aten::embedding':
            steps.append(cur); cur=[]
        cur.append(x)
    steps.append(cur)
    return recs, steps
def flushes_in(seg):
    """find gradient-sync flushes: pattern rec s7, wait s20, rec s20, wait s7 then s20 ops ... all_reduce"""
    out=[]
    i=0
    n=len(seg)
    while i<n:
        x=seg[i]
        if x['type']=='event_record' and x['stream']==S7 and i+3<n and seg[i+1]['type']=='event_wait' and seg[i+1]['stream']==S20 \
           and seg[i+2]['type']=='event_record' and seg[i+2]['stream']==S20 and seg[i+3]['type']=='event_wait' and seg[i+3]['stream']==S7:
            f={'i0':i,'ev_s7':x,'ev_s20':seg[i+2]}
            j=i+4
            f['div']=None; f['cat']=None; f['ar']=None; f['copies']=[]; f['other']=[]
            while j<n:
                y=seg[j]
                if y['type']=='op' and y['stream']==S20:
                    if y['name']=='aten::div_' and f['ar'] is None: f['div']=y
                    elif y['name']=='aten::cat' and f['ar'] is None: f['cat']=y
                    elif y['name']=='aten::copy_' and f['ar'] is not None: f['copies'].append(y)
                    else: f['other'].append(y)
                elif y['type']=='op' and y['stream']==S16 and y['name']=='nccl::all_reduce':
                    if f['ar'] is not None: break
                    f['ar']=y
                elif y['type']=='op' and y['stream']==S7: break
                elif y['type']=='event_record' and y['stream']==S7: break
                elif y['type']=='sync_device': break
                j+=1
            f['i1']=j
            out.append(f); i=j
        else: i+=1
    return out
if __name__=='__main__':
    for r in range(4):
        recs,steps=segment(r)
        print('rank',r,'segments',len(steps))
        for si,seg in enumerate(steps):
            fl=flushes_in(seg)
            pushes=[x for x in seg if x['type']=='op' and x['stream']==S7 and x['name']=='aten::copy_']
            desc=' '.join(f"[{'C' if f['cat'] else '-'}{len(f['copies'])}{'D' if f['div'] else '?'}]" for f in fl)
            print(f'  seg{si}: n={len(seg)} s7copies={len(pushes)} flushes={len(fl)} {desc}')
