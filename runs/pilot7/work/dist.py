from analyze import *
import collections
c=collections.Counter(); ca=collections.Counter()
for step in range(2,8):
    for name in NUMEL:
        if name=="tok.weight": continue
        for r in range(4):
            s,_=handed_over(r,step,name); c[s]+=1
        s,_=applied(step,name); ca[s]+=1
print(c, ca)
for step in (2,6):
    print("step",step)
    for name in ORDER:
        if name=="tok.weight": continue
        print(f"   {name:32s}", [handed_over(r,step,name)[0] for r in range(4)], applied(step,name)[0])
