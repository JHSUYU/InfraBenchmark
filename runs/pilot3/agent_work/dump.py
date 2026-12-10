import json, sys
rank = int(sys.argv[1]); step = int(sys.argv[2])
base = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/app/trace/'
recs = [json.loads(l) for l in open(f'{base}rank{rank}.jsonl')]
cur = None
for r in recs:
    if r['type'] == 'step_begin':
        cur = r['step']
    if cur != step: continue
    t = r['type']
    if t == 'op':
        print(f"{r['seq']:5d} op  s{r['stream']:<3} sub={r['t_submit_us']:10.1f} st={r['t_start_us']:10.1f} en={r['t_end_us']:10.1f} {r['name']:28s} {'|'.join(k[:60] for k in r['kernels'])}")
    elif t in ('event_record','event_wait'):
        print(f"{r['seq']:5d} {t[6:]:6s} s{r['stream']:<3} t={r['t_us']:10.1f} ev={r['event']}")
    elif t == 'sync_stream':
        print(f"{r['seq']:5d} SYNC_STREAM s{r['stream']} t={r['t_us']:10.1f}")
    elif t == 'sync_device':
        print(f"{r['seq']:5d} SYNC_DEVICE t={r['t_us']:10.1f}")
    elif t == 'sync_event':
        print(f"{r['seq']:5d} SYNC_EVENT ev={r['event']} t={r['t_us']:10.1f}")
    else:
        print(f"{r['seq']:5d} {t} {r}")
