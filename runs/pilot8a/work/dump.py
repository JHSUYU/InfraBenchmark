import json,sys
r=int(sys.argv[1])
recs=[json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
out=open(f'dump{r}.txt','w')
for d in recs:
    if d['type']=='op':
        print(d['seq'],'OP',d['name'],'s%d'%d['stream'],d['t_submit_us'],d['t_start_us'],d['t_end_us'],','.join(k[:30] for k in d['kernels']),file=out)
    else:
        print(d['seq'],d['type'],'e%s'%d.get('event'),'s%s'%d.get('stream'),d.get('t_us'),file=out)
