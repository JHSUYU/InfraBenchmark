import json,sys
f=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f):
    r=json.loads(l)
    if r['seq']<a or r['seq']>b: continue
    if r['type']=='op':
        print(f"{r['seq']:5d} op  s{r['stream']:<2} {r['name']:<45} sub={r['t_submit_us']:<10} [{r['t_start_us']}, {r['t_end_us']}] {','.join(k[:40] for k in r['kernels'])}")
    else:
        print(f"{r['seq']:5d} {r['type']:<12} ev={r.get('event','')} s={r.get('stream','')} t={r['t_us']}")
