import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
recs=[json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/app/trace/rank{r}.jsonl')]
for d in recs[a:b]:
    t=d['type']
    if t=='op':
        print(f"{d['seq']:6d} OP  s{d['stream']:<3d} {d['name']:<32s} sub={d['t_submit_us']:.0f} [{d['t_start_us']:.0f},{d['t_end_us']:.0f}] {','.join(k[:40] for k in d['kernels'])}")
    elif t in('event_record','event_wait'):
        print(f"{d['seq']:6d} {'REC' if t=='event_record' else 'WAIT'} s{d['stream']:<3d} ev{d['event']} t={d['t_us']:.0f}")
    else:
        print(f"{d['seq']:6d} {t} {d.get('stream','')} {d.get('event','')} t={d['t_us']:.0f}")
