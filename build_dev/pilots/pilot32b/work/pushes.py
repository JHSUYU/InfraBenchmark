import json,sys
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/app/trace/rank{r}.jsonl')]
def steps(recs):
    # step boundaries: first aten::embedding op per step
    starts=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::embedding']
    starts.append(len(recs))
    return [(starts[k],starts[k+1]) for k in range(len(starts)-1)]
def pushes(recs,a,b):
    out=[]
    i=a
    while i<b:
        x=recs[i]
        if x['type']=='event_record' and x['stream']==7 and i+1<b and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==22 and recs[i+1]['event']==x['event']:
            # next op on s22
            j=i+2
            while j<b and not (recs[j]['type']=='op' and recs[j]['stream']==22): j+=1
            out.append((i,j,recs[j]['name']))
            i=j
        i+=1
    return out
if __name__=='__main__':
    r=int(sys.argv[1])
    recs=load(r)
    for k,(a,b) in enumerate(steps(recs)):
        ps=pushes(recs,a,b)
        print('step',k,'n pushes',len(ps), ''.join('C' if p[2]=='aten::copy_' else 'x' for p in ps))
