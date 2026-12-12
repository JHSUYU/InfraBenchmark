import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
recs=[json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/app/trace/rank{r}.jsonl')]
for x in recs[a:b]:
    t=x['type']
    if t=='op':
        print(f"{x['seq']:6d} s{x['stream']:<3d} {x['name']:<34s} sub={x['t_submit_us']:.1f} [{x['t_start_us']:.1f},{x['t_end_us']:.1f}] dur={x['t_end_us']-x['t_start_us']:.1f} {','.join(k[:40] for k in x['kernels'])}")
    elif t in ('event_record','event_wait'):
        print(f"{x['seq']:6d} s{x['stream']:<3d} {t:<34s} ev={x['event']} t={x['t_us']:.1f}")
    else:
        print(f"{x['seq']:6d} {t} {x.get('stream','')} {x.get('event','')} t={x['t_us']:.1f}")
