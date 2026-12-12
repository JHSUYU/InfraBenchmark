import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/work')
from layout import *
from extract import extract
order=push_order(); CH=chunks(order); LAY=[chunk_layout(c) for c in CH]
for r in range(4):
    for s,st in extract(r).items():
        if s==1: continue
        chs=st['chunks']
        for k in range(8):  # chunk k (0-based) -> k+1
            lay,spans,n=LAY[k]
            if len(spans)>1: continue
            c=chs[k]; c2=chs[k+1]
            N=c['nccl']
            firstpush=c2['push'][0]
            if N['t_end_us']<firstpush['t_submit_us']:
                post=[o for o in c['s20'] if o['name']=='aten::copy_']
                lastpost=max([o['t_end_us'] for o in post],default=None)
                conflict = lastpost is not None and firstpush['t_start_us']<=lastpost
                print(f'rank{r} step{s} chunk{k+1}: NCCL end {N["t_end_us"]} < next push submit {firstpush["t_submit_us"]}; post-NCCL s20 copies end {lastpost}; first push start {firstpush["t_start_us"]} conflict={conflict}')
