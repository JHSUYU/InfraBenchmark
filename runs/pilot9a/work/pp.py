import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/app/trace/rank{r}.jsonl'):
    d=json.loads(l)
    if not (a<=d['seq']<b): continue
    t=d['type']
    if t=='op':
        print(f"{d['seq']:5d} op  s{d['stream']:<3d} {d['name']:<45s} sub={d['t_submit_us']:12.1f} [{d['t_start_us']:12.1f} .. {d['t_end_us']:12.1f}] {','.join(k[:30] for k in d['kernels'])}")
    elif t in ('event_record','event_wait'):
        print(f"{d['seq']:5d} {t[:8]:<8s} s{d['stream']:<3d} ev{d['event']:<4d} t={d['t_us']:12.1f}")
    else:
        print(f"{d['seq']:5d} {t:<12s} {d.get('stream','')} {d.get('event','')} t={d['t_us']:12.1f}")
