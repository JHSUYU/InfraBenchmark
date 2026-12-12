import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/app/trace/rank{r}.jsonl'):
    x=json.loads(l)
    if a<=x['seq']<b:
        if x['type']=='op':
            print(f"{x['seq']:6d} op  s{x['stream']:<3d} {x['name']:32s} sub={x['t_submit_us']:12.1f} [{x['t_start_us']:12.1f},{x['t_end_us']:12.1f}] {x['kernels']}")
        else:
            print(f"{x['seq']:6d} {x['type']:12s} s{x.get('stream','-')} ev={x.get('event','-')} t={x['t_us']}")
