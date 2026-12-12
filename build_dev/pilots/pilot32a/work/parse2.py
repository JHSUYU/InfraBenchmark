import json, sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse import *

def analyze(r):
    recs=load(r)
    ev_stream={}   # event -> stream of last record
    ev_rec={}      # event -> record index of last record
    pushes=[]      # list of dicts
    flushes=[]
    state=None
    cur_push=None
    cur_flush=None
    for i,d in enumerate(recs):
        t=d['type']
        if t=='event_record':
            ev_stream[d['event']]=d['stream']; ev_rec[d['event']]=i
        elif t=='event_wait' and d['stream']==22:
            src=ev_stream.get(d['event'])
            if src==7:
                cur_push={'wait':i,'wait_t':d['t_us'],'rec':ev_rec[d['event']],'copy':None}
                pushes.append(cur_push); state='push'
            elif src==26:
                state='part'
        elif t=='op' and d['stream']==22:
            if d['name']=='aten::copy_':
                if state=='push':
                    cur_push['copy']=i; state=None
                elif state=='part':
                    cur_flush['parts'].append(i)
                else:
                    print('unexpected copy',r,i)
            elif d['name'] in ('aten::cat','aten::div_'):
                if state!='flush':
                    cur_flush={'start':i,'parts':[],'cat':False}
                    flushes.append(cur_flush); state='flush'
                if d['name']=='aten::cat': cur_flush['cat']=True
        elif t=='op' and d['stream']==26 and d['name']=='nccl::reduce_scatter_tensor':
            cur_flush['rs']=i
    return recs,pushes,flushes

if __name__=='__main__':
    for r in range(4):
        recs,pushes,flushes=analyze(r)
        print(r,len(pushes),len(flushes))
        bs=expected_buckets()
        ok=True
        for j,f in enumerate(flushes):
            b=bs[j%38]
            if len(f['parts'])!=len(b): ok=False; print('mismatch',r,j,len(f['parts']),len(b))
        po=push_order()
        for j,p in enumerate(pushes):
            name=po[j%82]
            exp_copy = numel_of(name)<=CHUNK
            if (p['copy'] is not None)!=exp_copy: ok=False; print('copy mismatch',r,j,name)
        print('ok',ok)
