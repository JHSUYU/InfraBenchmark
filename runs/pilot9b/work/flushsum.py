import sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from parse import *
for r in range(4):
    recs=load(r)
    fl=flush_idx(recs)
    syncs=[i for i,x in enumerate(recs) if x['type']=='sync_device']
    line=[]
    for j,fi in enumerate(fl):
        nxt = fl[j+1] if j+1<len(fl) else len(recs)
        # count stream 7 copies between previous flush end and this flush
        prev = fl[j-1] if j>0 else 0
        c7=sum(1 for x in recs[prev:fi] if x['type']=='op' and x['stream']==7 and x['name']=='aten::copy_')
        s20=[x['name'][6:] for x in recs[fi:nxt] if x['type']=='op' and x['stream'] in (20,16)]
        n20c=sum(1 for x in recs[fi:nxt] if x['type']=='op' and x['stream']==20 and x['name']=='aten::copy_')
        hascat='C' if 'cat' in s20 else '-'
        line.append(f"{c7}/{hascat}{n20c}")
    print(r,' '.join(line))
