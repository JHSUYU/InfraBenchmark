import json, sys
import os
BASE=os.path.join(os.environ.get('APP_DIR', '/app'), 'trace') + '/'
def load(r):
    return [json.loads(l) for l in open(BASE+f'rank{r}.jsonl')]

def pushes(recs):
    """find push points: event_record on 7 immediately followed by event_wait on 22 same event"""
    out=[]
    for i in range(len(recs)-1):
        a,b=recs[i],recs[i+1]
        if a['type']=='event_record' and a['stream']==7 and b['type']=='event_wait' and b['stream']==22 and a['event']==b['event']:
            # next record on stream 22 after b
            nxt=None
            for j in range(i+2,len(recs)):
                c=recs[j]
                if c.get('stream')==22 or (c['type']=='event_record' and c['stream']==7 and j+1<len(recs) and recs[j+1]['type']=='event_wait' and recs[j+1]['stream']==22):
                    nxt=j;break
            out.append((i,nxt))
    return out
if __name__=='__main__':
    for r in range(4):
        recs=load(r)
        p=pushes(recs)
        print(r,len(p),len(p)/8)
