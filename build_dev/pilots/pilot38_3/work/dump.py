import json,sys
r=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open('../app/trace/rank%d.jsonl'%r):
    d=json.loads(l)
    if a<=d['seq']<b:
        t=d['type']
        if t=='op':
            k=','.join(x[:22] for x in d['kernels'])
            print(d['seq'],'OP',d['name'],'s%d'%d['stream'],'sub=%.0f'%d['t_submit_us'],'[%.0f,%.0f]'%(d['t_start_us'],d['t_end_us']),k)
        else:
            print(d['seq'],t.upper(),'ev=%s'%d.get('event'),'s%s'%d.get('stream'),'t=%.0f'%d['t_us'])
