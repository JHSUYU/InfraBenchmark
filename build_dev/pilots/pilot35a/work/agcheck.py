import sys; sys.path.insert(0,'.')
from parse import *
for r in range(4):
    L=load(r)
    n_unwaited=0; nag=0
    for i,d in enumerate(L):
        if d['type']=='op' and d['stream']==14 and d['name']=='nccl::all_gather_into_tensor':
            nag+=1
            ev=None; j0=None
            for j in range(i+1,i+4):
                e=L[j]
                if e['type']=='event_record' and e['stream']==14: ev=e['event']; j0=j; break
            w=None
            for e in L[j0+1:]:
                if e['type']=='event_wait' and e['event']==ev: w=e; break
                if e['type']=='event_record' and e['event']==ev: break
            if w is None:
                n_unwaited+=1
                if n_unwaited<10: print(r,'AG seq',d['seq'],'ev',ev,'no wait')
    print(r,'AGs',nag,'unwaited',n_unwaited)
