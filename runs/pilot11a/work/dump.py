import json,sys
r=int(sys.argv[1]); lo=int(sys.argv[2]); hi=int(sys.argv[3]); skip7 = len(sys.argv)>4
recs=[json.loads(l) for l in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/app/trace/rank{r}.jsonl')]
for x in recs[lo:hi]:
    t=x['type']
    if t=='op':
        if skip7 and x['stream']==7 and x['name'] not in ('aten::embedding','aten::_local_scalar_dense','aten::copy_'): continue
        print(f"{x['seq']:6d} op s{x['stream']:<3d} {x['name']:<40s} sub={x['t_submit_us']:<12} [{x['t_start_us']}, {x['t_end_us']}] dur={x['t_end_us']-x['t_start_us']:.0f} {','.join(k[:30] for k in x['kernels'])}")
    else:
        print(f"{x['seq']:6d} {t:<12s} s{x.get('stream','-')} ev={x.get('event','-')} t={x['t_us']}")
