import json,sys
def load(r):
    return [json.loads(l) for l in open(f'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36b/app/trace/rank{r}.jsonl')]

def steps(recs):
    ends=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::_foreach_add_']
    out=[];start=0
    for e in ends:
        out.append((start,e)); start=e+1
    return out

def events(recs, lo, hi):
    """find pushes and flushes in backward"""
    res=[]
    i=lo
    while i<hi:
        x=recs[i]
        if x['type']=='event_record' and x['stream']==7:
            # look for wait s22 next on same event
            j=i+1
            while j<hi and recs[j]['type']!='event_wait': j+=1
            if j<hi and recs[j]['stream']==22 and recs[j]['event']==x['event']:
                res.append(('push',i,j))
        if x['type']=='op' and x['stream']==22:
            res.append(('s22',i,x['name']))
        if x['type']=='op' and x['stream']==26:
            res.append(('s26',i,x['name']))
        i+=1
    return res

if __name__=='__main__':
    r=int(sys.argv[1]); s=int(sys.argv[2])
    recs=load(r)
    st=steps(recs)
    lo,hi=st[s]
    for e in events(recs,lo,hi):
        if e[0]=='push': print('PUSH', recs[e[1]]['seq'])
        else:
            x=recs[e[1]]; print('  ',e[0],x['seq'],x['name'],x['t_start_us'],x['t_end_us'], x['t_end_us']-x['t_start_us'])
