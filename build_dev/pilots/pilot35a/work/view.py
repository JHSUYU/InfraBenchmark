import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/app/trace/rank{r}.jsonl'):
    d=json.loads(l)
    if a<=d['seq']<b:
        if d['type']=='op':
            print(f"{d['seq']:6d} op  s{d['stream']:<3d} {d['name']:<35s} sub={d['t_submit_us']:<12} [{d['t_start_us']} - {d['t_end_us']}] {','.join(k[:40] for k in d['kernels'])}")
        else:
            print(f"{d['seq']:6d} {d['type']:<12s} s{d.get('stream','-')} ev={d.get('event','-')} t={d['t_us']}")
