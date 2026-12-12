import json,sys
r=int(sys.argv[1])
for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/trace/rank{r}.jsonl'):
    d=json.loads(l)
    t=d['type']
    if t=='op':
        k=','.join(x[:40] for x in d['kernels'])
        print(f"{d['seq']:5d} op  s{d['stream']:<3d} sub={d['t_submit_us']:<12} [{d['t_start_us']} - {d['t_end_us']}] {d['name']}  {k}")
    elif t in('event_record','event_wait'):
        print(f"{d['seq']:5d} {t[6:]:4s} s{d['stream']:<3d} t={d['t_us']} ev={d['event']}")
    elif t=='sync_stream':
        print(f"{d['seq']:5d} SYNC_STREAM s{d['stream']} t={d['t_us']}")
    elif t=='sync_device':
        print(f"{d['seq']:5d} SYNC_DEVICE t={d['t_us']}")
    elif t=='sync_event':
        print(f"{d['seq']:5d} SYNC_EVENT ev={d['event']} t={d['t_us']}")
