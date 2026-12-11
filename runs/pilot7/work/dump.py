import json,sys
f=sys.argv[1]
for l in open(f):
    r=json.loads(l)
    t=r['type']
    if t=='op':
        print(f"{r['seq']:5d} OP  s{r['stream']:<3d} sub={r['t_submit_us']:>12.1f} [{r['t_start_us']:>12.1f},{r['t_end_us']:>12.1f}] {r['name']} {','.join(k[:40] for k in r['kernels'])}")
    elif t in ('event_record','event_wait'):
        print(f"{r['seq']:5d} {t[6:].upper():4s} s{r['stream']:<3d} t={r['t_us']:>12.1f} ev{r['event']}")
    elif t=='sync_event':
        print(f"{r['seq']:5d} SYNCEV t={r['t_us']:>12.1f} ev{r['event']}")
    elif t=='sync_stream':
        print(f"{r['seq']:5d} SYNCST s{r['stream']} t={r['t_us']:>12.1f}")
    else:
        print(f"{r['seq']:5d} {t} t={r['t_us']:>12.1f}")
