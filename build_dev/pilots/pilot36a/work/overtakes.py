import sys,collections; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *
r=int(sys.argv[1])
recs=load(r); ops=build(recs)
byst=collections.defaultdict(list)
for o in ops: byst[o['stream']].append(o)
cnt=collections.Counter()
for a in ops:
    for s,lst in byst.items():
        if s==a['stream']: continue
        # ops on s issued after a (seq greater), not hb-after a, starting before a ends
        for b in lst:
            if b['seq']<=a['seq']: continue
            if b['t_start_us']>=a['t_end_us']: 
                continue
            if hb(a,b): continue
            cnt[(a['stream'],a['name'],s,b['name'])]+=1
for k,v in sorted(cnt.items(), key=lambda kv:-kv[1]): print(v,k)
