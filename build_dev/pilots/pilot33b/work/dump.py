import json,sys
f=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f):
    r=json.loads(l)
    if r['seq']<a: continue
    if r['seq']>b: break
    t=r['type']
    if t=='op':
        print(f"{r['seq']:6d} op  s{r['stream']:<3d} {r['name']:32s} sub={r['t_submit_us']:12.1f} [{r['t_start_us']:12.1f},{r['t_end_us']:12.1f}] {','.join(k[:40] for k in r['kernels'])}")
    elif t in('event_record','event_wait'):
        print(f"{r['seq']:6d} {t[6:]:4s} s{r['stream']:<3d} ev{r['event']:<5d} t={r['t_us']:12.1f}")
    else:
        print(f"{r['seq']:6d} {t} {r.get('stream','')} {r.get('event','')} t={r['t_us']:12.1f}")
