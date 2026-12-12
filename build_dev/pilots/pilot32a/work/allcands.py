import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
import events
from collections import Counter
tot=Counter()
for r in range(4):
    ev,copies,recs,st=events.build(r)
    frees={e[3]['tag']:e[0] for e in ev if e[2]=='free'}
    rows=[]
    for tag,(cs,ce,cseq,_,s,name) in sorted(copies.items(), key=lambda x:x[1][2]):
        tf=frees[tag]
        c=[]
        for e in ev:
            if e[2]=='alloc' and e[0]>tf and e[3]['w'] is not None and e[3]['w'][0]<ce:
                c.append(e[3]['tag'].split('.',1)[1]+('<' if e[3]['w'][1]<=cs else '~'))
        rows.append((s,name,c))
        tot[(name.split('.')[2], len(c)>0)]+=1
    for s in range(8):
        line=[]
        for (ss,name,c) in rows:
            if ss!=s: continue
            line.append(f"{name.split('.')[1]}{name.split('.')[2][2]}:{'+'.join(c) if c else '-'}")
        print(f"r{r} s{s} "+'  '.join(line))
print(tot)
