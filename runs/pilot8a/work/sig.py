from build import build
from collections import Counter
for r in range(4):
    recs,out=build(r)
    cnt=Counter()
    for st,chs in out.items():
        for c in chs:
            sig=[]
            for d in c['flush_rec']:
                if d['type']=='op': sig.append('%s@%d'%(d['name'].split('::')[1],d['stream']))
                else: sig.append('%s@%s'%(d['type'],d.get('stream')))
            s=' '.join(sig)
            cnt[(c['name'],s)]+=1
    for k,v in sorted(cnt.items()): print(r,v,k[0],k[1][:300])
