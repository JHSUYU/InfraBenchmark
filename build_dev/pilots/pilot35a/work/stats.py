import sys,json; sys.path.insert(0,'.')
from parse import *
import collections
res=collections.Counter()
rows=[]
for r in range(4):
    L=load(r); m,fa=step_regions(L)
    s7ops=[d for d in L if d['type']=='op' and d['stream']==7]
    for s in range(8):
        out=parse_backward(L,m[s],fa[s])
        for tok,d,_ in out:
            if tok[0]=='qcopy' and numel(tok[1])==286720:
                later=[o for o in s7ops if o['seq']>d['seq']]
                first=later[0]
                # count s7 ops that started before copy started
                nbefore=sum(1 for o in later if o['t_start_us']<d['t_start_us'])
                rows.append((r,s,tok[1],d['seq'],d['t_start_us'],d['t_end_us'],first['t_start_us'],nbefore))
                res[(r, nbefore==0)]+=1
print(res)
for row in rows:
    if row[7]<=3: print(row)
