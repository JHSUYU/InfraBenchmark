import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for line in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot34a/app/trace/rank{r}.jsonl'):
    d=json.loads(line)
    if d['seq']<a or d['seq']>=b: continue
    t=d['type']
    if t=='op':
        print(f"{d['seq']:6d} op  s{d['stream']:<3d} {d['name']:<35s} sub={d['t_submit_us']:<12} [{d['t_start_us']}, {d['t_end_us']}] {','.join(k[:40] for k in d['kernels'])}")
    elif t in('event_record','event_wait'):
        print(f"{d['seq']:6d} {t[6:]:<4s}s{d['stream']:<3d} ev{d['event']:<5d} t={d['t_us']}")
    else:
        print(f"{d['seq']:6d} {t} {d.get('stream','')} {d.get('event','')} t={d['t_us']}")
