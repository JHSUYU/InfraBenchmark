import json,sys,collections
for r in range(4):
    recs=[json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
    step=-1; phase=None; cnt=collections.Counter()
    for d in recs:
        if d['type']=='op':
            n=d['name']
            if n=='aten::embedding': step+=1; phase='F'
            elif n=='aten::nll_loss_backward': phase='B'
            elif n=='nccl::all_reduce': phase='S'
            cnt[(step,phase,n)]+=1
    out=[]
    for s in range(8):
        out.append(' '.join(f"{p}:ag{cnt[(s,p,'nccl::all_gather_into_tensor')]}/rs{cnt[(s,p,'nccl::reduce_scatter_tensor')]}" for p in 'FBS'))
    print(r,cnt[(-1,None,'nccl::all_gather_into_tensor')], ' | '.join(out))
