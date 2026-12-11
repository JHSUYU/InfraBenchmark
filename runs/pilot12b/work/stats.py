from sim import run, classify
import collections
for r in range(4):
    ev,A=run(r)
    res=classify(ev,r)
    c=collections.Counter()
    for (m,p),(st,why) in res.items():
        c[(m%3 if m else 'm0', st)]+=1
    print(r, sorted(c.items(), key=str))
    # list unknowns
    for (m,p),(st,why) in res.items():
        if st=='unknown': print('   U', m, p, [w for w in why if w[1]=='unknown'])
