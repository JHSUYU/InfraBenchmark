import json, sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
recs=[json.loads(l) for l in open(f'app/trace/rank{r}.jsonl')]
for x in recs[a:b]:
    if x['type']=='op':
        print(f"{x['seq']:5d} op  s{x['stream']:<3d} {x['name']:<45s} sub={x['t_submit_us']:<12} st={x['t_start_us']:<12} en={x['t_end_us']:<12} {','.join(k[:40] for k in x['kernels'])}")
    else:
        print(f"{x['seq']:5d} {x['type']:<12s} s{x.get('stream')} ev={x.get('event')} t={x['t_us']}")
