import json, sys, collections
for r in range(4):
    recs=[json.loads(l) for l in open(f'app/trace/rank{r}.jsonl')]
    c=collections.Counter()
    for x in recs:
        if x['type']=='op': c[(x['type'],x['name'],x['stream'])]+=1
        else: c[(x['type'],x.get('stream'))]+=1
    print('rank',r,len(recs))
    for k,v in sorted(c.items(), key=lambda kv:-kv[1]): print('   ',k,v)
