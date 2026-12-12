import json,sys
rank=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
recs=[json.loads(l) for l in open(f'app/trace/rank{rank}.jsonl')]
for r in recs[a:b]:
    t=r['type']
    if t=='op':
        print(f"{r['seq']:6d} OP  s{r['stream']:<3d} {r['name']:<32s} sub={r['t_submit_us']:<11} [{r['t_start_us']} - {r['t_end_us']}] {','.join(k[:30] for k in r['kernels'])}")
    elif t in('event_record','event_wait'):
        print(f"{r['seq']:6d} {t[:9]:9s} ev{r['event']} s{r['stream']} t={r['t_us']}")
    else:
        print(f"{r['seq']:6d} {t} {dict((k,v) for k,v in r.items() if k not in ('seq','type'))}")
