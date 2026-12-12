import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from sim import *
r=int(sys.argv[1]); order=sys.argv[2]; s=sys.argv[3]
res,A=run(r,order)
segs=sorted(set(b['seg'] for b in A.blocks))
print('segments',segs)
for h in A.hist:
    if h['tag'].startswith(f's{s}.') or (h['tag'].startswith('F') ):
        pass
G=1146880
for h in A.hist:
    print(f"{h['t']:.0f} {h['tag']:16s} addr={(h['addr']-h['addr']%1)/G:8.3f}G bsize={h['bsize']/G:.3f}G")
