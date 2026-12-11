import json, sys
base = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/trace/'
out = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/work/'
for r in range(4):
    recs = [json.loads(l) for l in open(base + f'rank{r}.jsonl')]
    with open(out + f'rank{r}.txt', 'w') as f:
        for x in recs:
            if x['type'] == 'op':
                k = ','.join(s[:40] for s in x['kernels'])
                f.write(f"{x['seq']:5d} OP {x['name']:<45s} s{x['stream']:<3d} sub={x['t_submit_us']:<11} st={x['t_start_us']:<11} en={x['t_end_us']:<11} [{k}]\n")
            else:
                d = {k: v for k, v in x.items() if k not in ('seq', 'type')}
                f.write(f"{x['seq']:5d} {x['type']:<14s} {d}\n")
