import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from parse import *
r=int(sys.argv[1]); k=int(sys.argv[2])  # k-th forward in file
recs=load(r)
fwd,fl=steps(recs)
start=fwd[k]; end=fwd[k+1] if k+1<len(fwd) else len(recs)
for x in recs[start:end]:
    if x['type']=='op':
        if x['stream']==7 and x['name'] not in ('aten::copy_',) and not sys.argv[3:]: continue
        print(x['seq'],'OP',x['stream'],x['name'],x['t_submit_us'],x['t_start_us'],x['t_end_us'],len(x['kernels']))
    else:
        print(x['seq'],x['type'],x.get('event'),x.get('stream'),x.get('t_us'))
