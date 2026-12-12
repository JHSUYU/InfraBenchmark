import json
TR='/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/app/trace'
def load(r):
    return [json.loads(l) for l in open(f'{TR}/rank{r}.jsonl')]

def extract(r):
    recs=load(r)
    step=1
    steps={}
    st=None
    def newstep(s):
        return {'step':s,'chunks':[],'pending':[], 'inbwd': (s==1), 'done':False}
    st=newstep(1); steps[1]=st
    i=0
    n=len(recs)
    while i<n:
        x=recs[i]
        if x['type']=='op' and x['name']=='aten::embedding':
            step+=1; st=newstep(step); steps[step]=st
        if st['done']:
            i+=1; continue
        if x['type']=='op' and x['name']=='aten::nll_loss_backward':
            st['inbwd']=True
        if x['type']=='sync_device' and st['inbwd'] and st['chunks']:
            st['done']=True
        if st['inbwd']:
            if x['type']=='op' and x['stream']==7 and x['name']=='aten::copy_':
                st['pending'].append(x)
            # flush start: event_record on s7 followed by event_wait on s20
            if x['type']=='event_record' and x['stream']==7 and i+1<n and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==20:
                ch={'push':st['pending'],'s20':[], 'nccl':None,'flush_t':x['t_us'],'seq':x['seq']}
                st['pending']=[]
                st['chunks'].append(ch)
            elif st['chunks'] and x['type']=='op' and x['stream']==20:
                st['chunks'][-1]['s20'].append(x)
            elif st['chunks'] and x['type']=='op' and x['stream']==16 and x['name']=='nccl::all_reduce':
                st['chunks'][-1]['nccl']=x
        i+=1
    return steps

if __name__=='__main__':
    for r in range(4):
        steps=extract(r)
        for s,st in steps.items():
            print('rank',r,'step',s,'nchunks',len(st['chunks']),'pushcounts',[len(c['push']) for c in st['chunks']],
                  's20',[''.join({'aten::div_':'D','aten::cat':'K','aten::copy_':'C'}[o['name']] for o in c['s20']) for c in st['chunks']])
