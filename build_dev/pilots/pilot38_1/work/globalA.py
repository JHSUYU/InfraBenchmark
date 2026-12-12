from race import *
import collections
cnt=collections.Counter(); byb=collections.defaultdict(collections.Counter)
for r in range(4):
    for k in range(2,8):
        for n in order[:-1]:
            s=summarize(handed(r,k,n,modelA)); cnt[s]+=1; byb[bidx(n)+1][s]+=1
print('handed',cnt)
for b in sorted(byb): print('  bucket',b,dict(byb[b]))
