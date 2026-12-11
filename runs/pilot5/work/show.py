import json, sys
r = int(sys.argv[1]); a = int(sys.argv[2]); b = int(sys.argv[3])
for line in open(f'/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/trace/rank{r}.jsonl'):
    d = json.loads(line)
    if d['seq'] < a or d['seq'] >= b: continue
    t = d['type']
    if t == 'op':
        print(f"{d['seq']:5d} op   s{d['stream']:<3d} {d['name']:<45s} sub={d['t_submit_us']:<11} [{d['t_start_us']}, {d['t_end_us']}] {','.join(d['kernels'])}")
    elif t in ('event_record','event_wait'):
        print(f"{d['seq']:5d} {t[6:]:<4s} s{d['stream']:<3d} ev{d['event']:<4d} t={d['t_us']}")
    else:
        print(f"{d['seq']:5d} {t} {d}")
