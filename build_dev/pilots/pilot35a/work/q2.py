import sys,json; sys.path.insert(0,'.')
from parse import *
Q=json.load(open('../app/questions.json'))
cache={}
def get(r):
    if r not in cache:
        L=load(r); m,fa=step_regions(L); cache[r]=(L,m,fa)
    return cache[r]
def show(r,s,p):
    L,m,fa=get(r)
    out=parse_backward(L,m[s],fa[s])
    qc=[x for x in out if x[0]==('qcopy',p)]
    if not qc: print(r,s,p,'no qcopy'); return
    c=qc[0][1]
    print(f'== rank{r} step{s} {p}: qcopy seq{c["seq"]} sub {c["t_submit_us"]} exec [{c["t_start_us"]},{c["t_end_us"]}]')
    # list s7 ops after c until one starts after c end
    for d in L[c['seq']+1:]:
        if d['type']=='op' and d['stream']==7:
            if d['t_start_us']>c['t_end_us']: 
                print('   first s7 op after copy end:',d['seq'],d['name'],d['t_start_us']); break
            if d['name'] in ('aten::mm','aten::copy_','aten::cat','aten::clone','aten::add','aten::embedding_dense_backward'):
                print('   ',d['seq'],d['name'],d['t_start_us'],d['t_end_us'],d['kernels'][:2])
for e in Q['local_gradient']:
    show(e['rank'],e['step'],e['tensor'])
