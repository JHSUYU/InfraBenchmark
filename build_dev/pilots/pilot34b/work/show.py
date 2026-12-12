import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f'../app/trace/rank{r}.jsonl'):
    d=json.loads(l)
    if not (a<=d['seq']<b): continue
    t=d['type']
    if t=='op':
        print(f"{d['seq']:6d} OP  s{d['stream']:<3} {d['name']:<32} sub={d['t_submit_us']:<11} [{d['t_start_us']} , {d['t_end_us']}] {','.join(k[:40] for k in d['kernels'])}")
    elif t in('event_record','event_wait'):
        print(f"{d['seq']:6d} {'REC ' if t=='event_record' else 'WAIT'} s{d['stream']:<3} ev{d['event']:<5} t={d['t_us']}")
    else:
        print(f"{d['seq']:6d} {t} {d.get('stream','')} {d.get('event','')} t={d['t_us']}")
