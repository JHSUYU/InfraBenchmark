import json,sys
r=int(sys.argv[1])
recs=[json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
out=open(f'dump{r}.txt','w')
for d in recs:
    t=d['type']
    if t=='op':
        k=','.join(x[:30] for x in d['kernels'])
        out.write(f"{d['seq']:6d} OP  s{d['stream']:<3d} {d['name']:<40s} sub={d['t_submit_us']:.1f} [{d['t_start_us']:.1f},{d['t_end_us']:.1f}] {k}\n")
    elif t in('event_record','event_wait'):
        out.write(f"{d['seq']:6d} {t[6:].upper():4s} s{d['stream']:<3d} ev{d['event']} t={d['t_us']}\n")
    elif t=='sync_stream':
        out.write(f"{d['seq']:6d} SYNCS s{d['stream']} t={d['t_us']}\n")
    elif t=='sync_device':
        out.write(f"{d['seq']:6d} SYNCD t={d['t_us']}\n")
    elif t=='sync_event':
        out.write(f"{d['seq']:6d} SYNCE ev{d['event']} t={d['t_us']}\n")
    else:
        out.write(str(d)+'\n')
