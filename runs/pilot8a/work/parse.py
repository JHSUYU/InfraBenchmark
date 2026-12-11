import json
from model import *
ORDER=push_order()
CHUNKS=chunks(ORDER)
def load(r):
    return [json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
def parse(r):
    recs=load(r)
    # identify steps by FWD (aten::embedding); step number: first FWD in file is step 2
    steps={}
    step=1
    i=0
    # find indices of flush starts
    flush_idx=[k for k,d in enumerate(recs) if d['type']=='event_record' and d['stream']==7 and k+1<len(recs) and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==20]
    fwd_idx=[k for k,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::embedding']
    bwd_idx=[k for k,d in enumerate(recs) if d['type']=='op' and d['name']=='aten::nll_loss_backward']
    syncdev=[k for k,d in enumerate(recs) if d['type']=='sync_device']
    result={}
    for si,b in enumerate(bwd_idx):
        st=2+si
        fl=[k for k in flush_idx if k>b][:10]
        # copies on s7 between bwd start and flushes
        chunks_out=[]
        prev=b
        for ci,f in enumerate(fl):
            copies=[recs[k] for k in range(prev,f) if recs[k]['type']=='op' and recs[k]['stream']==7 and recs[k]['name']=='aten::copy_' and recs[k]['kernels']==['Memcpy DtoD']]
            chunks_out.append({'pushcopies':copies,'flush_idx':f})
            prev=f
        result[st]=chunks_out
    return recs,result
if __name__=='__main__':
    for r in range(4):
        recs,res=parse(r)
        for st,ch in res.items():
            print(r,st,[len(c['pushcopies']) for c in ch])
