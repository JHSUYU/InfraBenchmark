import json,collections
for r in range(4):
    recs=[json.loads(l) for l in open(f"../app/trace/rank{r}.jsonl")]
    pat=collections.Counter()
    for i,x in enumerate(recs):
        if x['type'] in('event_record','event_wait'):
            prev=recs[i-1]; 
            key=(x['type'],x['stream'], prev['type'], prev.get('stream'), prev.get('name',''))
            pat[key]+=1
    print("rank",r)
    for k,v in pat.most_common(): print("   ",v,k)
