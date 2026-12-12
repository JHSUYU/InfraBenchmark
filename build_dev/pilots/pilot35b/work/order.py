from parse import *
recs=load(0)
p=pushes(recs)
for k,(i,nxt) in enumerate(p[:82]):
    n=recs[nxt] if nxt is not None else None
    packed = n is not None and n['type']=='op' and n['name']=='aten::copy_' and n['stream']==22
    # prior stream-7 op
    prev=[x for x in recs[max(0,i-6):i] if x['type']=='op' and x['stream']==7]
    print(k, recs[i]['seq'], 'packed' if packed else 'NOT', [x['name'] for x in prev][-3:])
