import json
from layout import *
BASE='/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/trace/'
def load(r):
    return [json.loads(l) for l in open(BASE+f'rank{r}.jsonl')]
def steps(recs):
    # split: step k (1..7) starts at k-th aten::embedding op
    idx=[i for i,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::embedding']
    out={}
    bounds=idx+[len(recs)]
    first=8-len(idx)
    out[first-1]=recs[:idx[0]]
    for k in range(len(idx)):
        out[first+k]=recs[bounds[k]:bounds[k+1]]
    return out
def analyze(seg):
    # find backward start: nll_loss_backward
    i0=[i for i,d in enumerate(seg) if d['type']=='op' and d['name']=='aten::nll_loss_backward']
    i0=i0[0] if i0 else 0
    # end: first sync_device after i0
    i1=[i for i,d in enumerate(seg) if i>i0 and d['type']=='sync_device'][0]
    bw=seg[i0:i1+1]
    # flushes: pattern record s7, wait s20, record s20, wait s7
    flushes=[];hooks=[];cur=None
    i=0
    events=[]
    while i<len(bw):
        d=bw[i]
        if d['type']=='event_record' and d['stream']==7 and i+3<len(bw) and bw[i+1]['type']=='event_wait' and bw[i+1]['stream']==20:
            cur={'start':d,'ops':[],'hooks_before':len(hooks)}
            flushes.append(cur); events.append(('F',len(flushes)))
            i+=4;continue
        if d['type']=='op' and d['stream']==7 and d['name']=='aten::copy_':
            hooks.append(d); events.append(('H',d))
        elif d['type']=='op' and d['stream'] in (16,20):
            cur['ops'].append(d)
        elif d['type'] in ('event_wait','event_record') and d['stream'] in (16,20):
            cur['ops'].append(d)
        i+=1
    return bw,flushes,hooks,events
if __name__=='__main__':
    import sys
    for r in range(4):
        S=steps(load(r))
        for k in sorted(S):
            if k==min(S): continue
            bw,fl,hk,ev=analyze(S[k])
            print(r,k,'hooks',len(hk),'flushes',len(fl),[f['hooks_before'] for f in fl])
