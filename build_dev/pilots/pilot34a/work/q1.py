import sys; sys.path.insert(0,'.')
from parse import *
Q=[(2,5,'blocks.4.fc2.weight'),(1,2,'blocks.1.fc2.weight'),(1,2,'blocks.2.fc2.weight'),(3,6,'blocks.5.fc2.weight'),
   (0,3,'blocks.5.attn.in_proj_weight'),(1,1,'blocks.3.fc2.weight'),(0,7,'blocks.5.fc1.weight')]
cache={}
def get(r):
    if r not in cache:
        cache[r]=steps(load(r))
    return cache[r]
def show(r,si,name,n7=12):
    s=get(r)[si]
    a=analyze_step(s)
    x=[e for e in a if e['name']==name][0]
    print(f'== rank {r} step {si} {name}')
    # print producer ops: s7 ops before wait (last 6)
    i=x['widx']
    prev=[d for d in s[:i] if d['type']=='op' and d['stream']==7][-5:]
    for d in prev: print('   prev s7', d['seq'], d['name'], d['t_start_us'], d['t_end_us'])
    w=s[i]; print('   wait22 at host', w['t_us'], 'seq', w['seq'])
    if x['copy']:
        j,c=x['copy']; print('   COPY s22 seq',c['seq'],'sub',c['t_submit_us'],'run',c['t_start_us'],c['t_end_us'])
        start=j
    else:
        start=i
        # show s22 ops after
        k=0
        for d in s[i+1:]:
            if d['type']=='op' and d['stream'] in (22,26):
                print('   s22/26', d['seq'], d['name'], d['t_start_us'], d['t_end_us']); k+=1
                if k>4: break
    k=0
    for d in s[start+1:]:
        if d['type']=='op' and d['stream']==7:
            print('   next s7', d['seq'], d['name'], 'sub',d['t_submit_us'], d['t_start_us'], d['t_end_us'], d['kernels'][-1][:30])
            k+=1
            if k>=n7: break
for q in Q: show(*q)
