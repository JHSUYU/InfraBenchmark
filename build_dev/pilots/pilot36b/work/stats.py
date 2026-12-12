import json,sys,collections
for r in range(4):
    recs=[json.loads(l) for l in open(f'../app/trace/rank{r}.jsonl')]
    c=collections.Counter()
    for x in recs:
        if x['type']=='op': c[(x['type'],x['stream'],x['name'])]+=1
        else: c[(x['type'],x.get('stream'))]+=1
    print('rank',r,len(recs))
    for k,v in sorted(c.items(),key=lambda kv:str(kv[0])): print('  ',k,v)
