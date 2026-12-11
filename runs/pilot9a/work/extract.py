import json, sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/work')
from model import *
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/app/trace/rank{r}.jsonl')]
def extract(r):
    recs=load(r)
    # find flush starts: div_ on s20
    flush_idx=[i for i,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::div_' and d['stream']==20]
    # group flushes into steps: steps end with sync_device after B10 flush
    # The 10th flush of each step is followed by sync_device before any s7 op.
    # assign bucket numbers: work backwards: last flush of each step is B10
    # identify B10 flushes: those followed (before next s7 op) by sync_device
    b10=[]
    for i in flush_idx:
        j=i+1
        while j<len(recs):
            e=recs[j]
            if e['type']=='sync_device': b10.append(i); break
            if e['type']=='op' and e['stream']==7: break
            if e['type']=='event_record' and e['stream']==7: break
            j+=1
    steps=[]  # list of dict bucket->flush info
    nsteps=len(b10)
    first_step=8-nsteps  # last step is 7
    res={}
    for si,bi in enumerate(b10):
        step=first_step+si
        pos=flush_idx.index(bi)
        fl={}
        for k in range(10,0,-1):
            p=pos-(10-k)
            if p<0: break
            if si>0 and flush_idx[p] <= b10[si-1]: break
            fl[k]=flush_idx[p]
        res[step]=fl
    return recs,res
def flush_ops(recs,i):
    """ops belonging to flush starting with div_ at index i"""
    d=recs[i]; out={'div':d,'cat':None,'ar':None,'s20copies':[], 'host_last':None}
    j=i+1
    while j<len(recs):
        e=recs[j]
        if e['type']=='op' and e['stream']==7: break
        if e['type']=='sync_device': break
        if e['type']=='event_record' and e['stream']==7: break
        if e['type']=='op' and e['name']=='aten::cat' and e['stream']==20: out['cat']=e
        if e['type']=='op' and e['name']=='nccl::all_reduce': out['ar']=e
        if e['type']=='op' and e['stream']==20 and e['name']=='aten::copy_': out['s20copies'].append(e)
        j+=1
    out['end_index']=j
    # host time of last record of flush
    last=recs[j-1]
    out['host_last']=last.get('t_submit_us',last.get('t_us'))
    return out
def s7copies_between(recs,a,b):
    return [recs[j] for j in range(a,b) if recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::copy_']
if __name__=='__main__':
    for r in range(4):
        recs,res=extract(r)
        print('rank',r,{s:sorted(v.keys()) for s,v in res.items()})
