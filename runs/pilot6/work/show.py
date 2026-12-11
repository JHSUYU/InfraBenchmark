import json,sys
f=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
for l in open(f):
    r=json.loads(l)
    if a<=r['seq']<b:
        if r['type']=='op':
            print(r['seq'],'OP',r['stream'],r['name'],r['t_submit_us'],r['t_start_us'],r['t_end_us'],','.join(k[:40] for k in r['kernels']))
        else:
            print(r['seq'],r['type'],r.get('stream'),r.get('event'),r['t_us'])
