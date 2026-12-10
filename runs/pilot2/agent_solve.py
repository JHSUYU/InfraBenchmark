import json,statistics,sys
sys.path.insert(0,'work')
from timeline import load,parse_step
R=int(sys.argv[1]); ST=int(sys.argv[2])
# alignment via collective end times
colls={}
for r in range(4):
    recs=[json.loads(l) for l in open(f'app/trace/rank{r}.jsonl')]
    colls[r]=[x for x in recs if x['type']=='op' and x['name'].startswith('nccl::')]
n=len(colls[0])
off={r:statistics.median([colls[r][i]['t_end_us']-colls[R][i]['t_end_us'] for i in range(n)]) for r in range(4)}
idx={id(c):i for i,c in enumerate(colls[R])}
steps=load(R)
cp,bk,bw=parse_step(steps[ST])
def lastjoin(ar):
    i=[k for k,c in enumerate(colls[R]) if c['seq']==ar['seq']][0]
    return max(colls[r][i]['t_start_us']-off[r] for r in range(4))
def solve(model):
    res={}
    for kind in ('weight','bias'):
        for buf in (0,1):
            blocks=[b for b in range(11,-1,-1) if (11-b)%2==buf]
            writes=[]  # (s,e,label)
            for b in blocks:
                c=cp[(b,kind)]; writes.append((c['t_start_us'],c['t_end_us'],('copy',b)))
            wins={}
            for b in blocks:
                ar=bk[b]['ar']
                s=ar['t_start_us'] if model=='a' else lastjoin(ar)
                wins[b]=(s,ar['t_end_us'])
                writes.append((s,ar['t_end_us'],('ar',b)))
            for b in blocks:
                ws,we=wins[b]
                # copies overlapping the read window -> unknown
                if any(lab[0]=='copy' and not (e<ws or s>we) for s,e,lab in writes):
                    res[f'blocks.{b}.{kind}']='unknown'; continue
                # possible contents at ws: consider writes ending before ws
                prior=[(s,e,lab) for s,e,lab in writes if e<ws]
                prior.sort(key=lambda w:w[1])
                last=prior[-1]
                # writes that overlap with the last one (ambiguous order)
                cands={last[2]}
                for s,e,lab in prior[:-1]:
                    if e>=last[0]: cands.add(lab)
                vals=set('other' if lab[0]=='ar' else lab[1] for lab in cands)
                res[f'blocks.{b}.{kind}']=vals.pop() if len(vals)==1 else 'unknown'
    return res
a=solve('a'); b=solve('b')
for k in range(12):
    for kind in ('weight','bias'):
        key=f'blocks.{k}.{kind}'
        print(f'{key:18s} a={a[key]!s:8s} b={b[key]!s:8s}')
