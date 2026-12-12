from raceB import *
import collections
cnt=collections.Counter(); byb=collections.defaultdict(collections.Counter)
for r in range(4):
    for k in range(2,8):
        for n in order[:-1]:
            s,_=handedB(r,k,n); cnt[s]+=1; byb[bidx(n)+1][s]+=1
print('handed',cnt)
for b in sorted(byb): print('  bucket',b,dict(byb[b]))
ca=collections.Counter(); bya=collections.defaultdict(collections.Counter)
for k in range(2,8):
    for n in order[:-1]:
        s,_=appliedB(k,n); ca[s]+=1; bya[bidx(n)+1][s]+=1
print('applied',ca)
for b in sorted(bya): print('  bucket',b,dict(bya[b]))
