import sys,json; sys.path.insert(0,'.')
from parse import *
Q=json.load(open('../app/questions.json'))
data={}
for r in range(4):
    L=load(r); m,fa=step_regions(L)
    for s in range(8):
        out=parse_backward(L,m[s],fa[s])
        data[(r,s)]=(L,out)
def info(r,s,p):
    L,out=data[(r,s)]
    push=[x for x in out if x[0]==('push',p)][0]
    qc=[x for x in out if x[0]==('qcopy',p)]
    pc=[x for x in out if x[0]==('pcopy',p)]
    print(f'rank{r} step{s} {p}: push wait seq{push[1]["seq"]} t={push[1]["t_us"]}  s7rec seq{push[2]["seq"]}')
    if qc:
        c=qc[0][1]; print(f'   qcopy seq{c["seq"]} sub={c["t_submit_us"]} [{c["t_start_us"]},{c["t_end_us"]}]')
        # s7 ops issued after push and starting before copy end
        later=[d for d in L if d['type']=='op' and d['stream']==7 and d['seq']>c['seq'] and d['t_start_us']<c['t_end_us']]
        print('   s7 ops after, starting before copy end:',len(later), [(d['seq'],d['name'],d['t_start_us']) for d in later[:6]])
    for x in pc:
        c=x[1]; print(f'   pcopy seq{c["seq"]} [{c["t_start_us"]},{c["t_end_us"]}]')
for e in Q['local_gradient']:
    info(e['rank'],e['step'],e['tensor'])
