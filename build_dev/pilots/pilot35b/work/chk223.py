from parse import load
import collections
for r in range(4):
    recs=load(r)
    c=collections.Counter()
    for i,x in enumerate(recs):
        if x['type']=='event_record' and x['stream']==22:
            nx=recs[i+1]
            kind = 'pre-nccl' if (nx['type']=='event_wait' and nx['stream']==26 and nx['event']==x['event']) else 'other'
            c[(kind, x['event'] if kind=='pre-nccl' else 'x')]+=1
    print(r,c)
