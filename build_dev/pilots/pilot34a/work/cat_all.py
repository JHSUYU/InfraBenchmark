import sys; sys.path.insert(0,'.')
from parse import *
import collections
def s7ops_after(s, idx):
    return [d for d in s[idx+1:] if d['type']=='op' and d['stream']==7]
res=collections.Counter()
rows=[]
for r in range(4):
    st=steps(load(r))
    for si,s in enumerate(st):
        a=analyze_step(s)
        for x in a:
            if not x['copy']: continue
            j,c=x['copy']
            nxt=s7ops_after(s,j)
            # number of s7 ops (submitted after) that started before copy start / that overlap
            before=[d for d in nxt if d['t_end_us']<=c['t_start_us']]
            overlap=[d for d in nxt if d['t_start_us']<c['t_end_us'] and d['t_end_us']>c['t_start_us']]
            rows.append((r,si,x['name'],c['t_start_us'],c['t_end_us'],len(before),len(overlap),[d['name'][6:] for d in before][:12]))
for row in rows:
    if 'fc' in row[2] and 'weight' in row[2]:
        print(row[:7], row[7])
