# Build full list of large-pool (compute stream) allocator events per rank from the trace.
import json, pickle
from parse import load
wres=pickle.load(open('weights.pkl','rb'))
S=1146880; INP=1228800; TOK=1310720
def build(r):
    recs=load(r)
    roles={}
    for (rr,s,b),v in wres.items():
        if rr!=r: continue
        for w in ('fc2','fc1'):
            roles[v[w+'_mmw']['seq']]=('Y',(s,b,w))
            roles[v[w+'_clone']['seq']]=('X',(s,b,w))
            roles[v[w+'w_push']['seq']]=('push',(s,b,w))
    ev=[]
    n=len(recs)
    step=-1
    after_lsm=0
    pending_free_after_flush=[]   # ids to free (immediately) after the next flush end
    inproj_pending=None; tok_grad=None
    cats_seen=0
    inB=False
    i=0
    nid=[0]
    def new(): nid[0]+=1; return nid[0]
    cur_tok=None
    while i<n:
        d=recs[i]
        if d['type']=='op' and d['stream']==7:
            nm=d['name']
            if nm=='aten::embedding': step+=1; inB=False
            if nm=='aten::nll_loss_backward': inB=True
            if nm=='aten::_log_softmax_backward_data': after_lsm=2
            elif nm=='aten::mm' and after_lsm:
                after_lsm-=1
                if after_lsm==0:
                    t1=new(); ev.append(('alloc',d['t_submit_us'],t1,TOK,('T1',step),d)); cur_tok=[t1]
            if d['seq'] in roles:
                kind,key=roles[d['seq']]
                if kind in ('Y','X'):
                    bid=new(); ev.append(('alloc',d['t_submit_us'],bid,S,(kind,)+key,d))
                    if kind=='Y': ylast=bid
                    else: xlast=bid; xmap=bid
                    roles[d['seq']]=(kind,key,bid)
            if nm=='aten::cat' and inB:
                cats_seen+=1
                # in_proj weight grad: the longer of a pair of consecutive cats; use the second cat of the pair
                nxt=recs[i+1]
                if nxt['type']=='op' and nxt['stream']==7 and nxt['name']=='aten::cat':
                    pass
                else:
                    bid=new(); ev.append(('alloc',d['t_submit_us'],bid,INP,('INP',step),d)); inproj_pending=bid
            if nm=='aten::embedding_dense_backward':
                t2=new(); ev.append(('alloc',d['t_submit_us'],t2,TOK,('T2',step),d)); cur_tok.append(t2)
            if nm=='aten::add' and cur_tok and len(cur_tok)==2 and recs[i-1].get('name')=='aten::embedding_dense_backward':
                t3=new(); ev.append(('alloc',d['t_submit_us'],t3,TOK,('T3',step),d))
                ev.append(('free',d['t_submit_us']+1,cur_tok[0])); ev.append(('free',d['t_submit_us']+2,cur_tok[1]))
                cur_tok=[t3]
                # next s7 copy_ = clone T4
                j=i+1
                while not (recs[j]['type']=='op' and recs[j]['stream']==7): j+=1
                c=recs[j]
                assert c['name']=='aten::copy_', c
                t4=new(); ev.append(('alloc',c['t_submit_us'],t4,TOK,('T4',step),c)); tok_grad=t4
                pending_free_after_flush.append(('tokflush',t3))
        if d['type']=='op' and d['seq'] in roles and roles[d['seq']][0]=='push':
            key=roles[d['seq']][1]
            # find X id
            xid=[e[2] for e in ev if e[0]=='alloc' and e[4]==('X',)+key][0]
            yid=[e[2] for e in ev if e[0]=='alloc' and e[4]==('Y',)+key][0]
            ev.append(('free',d['t_submit_us'],xid,('pushX',)+key,d))
            pending_free_after_flush.append(('Y',yid))
        if d['type']=='op' and d['stream']==22 and d['name']=='aten::div_':
            j=i-1
            while not (recs[j]['type']=='op' and recs[j]['stream']==22): j-=1
            used=True
            if recs[j]['name']=='aten::copy_':
                for k in range(j+1,i):
                    e=recs[k]
                    if e['type']=='event_record' and e['stream']==22 and e['event']!=223: used=False
            k=i+1; rs=None; last=None
            while k<n:
                e=recs[k]
                if e['type']=='op' and e['stream']==26 and rs is None: rs=e
                if e['type']=='op' and e['stream']==22: last=e
                if e['type']=='event_record' and e['stream']==22 and e['event']!=223: break
                k+=1
            endrec=recs[k]
            done=max(last['t_end_us'], rs['t_end_us'])
            t=endrec['t_us']
            ev.append(('flush',t,used,done,d))
            if not used:
                # in_proj or tok flush: grad freed pending until done
                if inproj_pending is not None and tok_grad is None:
                    ev.append(('pfree',t+0.5,inproj_pending,done)); inproj_pending=None
                elif tok_grad is not None:
                    ev.append(('pfree',t+0.5,tok_grad,done)); tok_grad=None
            for kind,bid in pending_free_after_flush:
                ev.append(('free',t+1,bid))
            pending_free_after_flush=[]
            i=k
        i+=1
    ev.sort(key=lambda e:e[1])
    return ev
if __name__=='__main__':
    allev={r:build(r) for r in range(4)}
    pickle.dump(allev,open('events2.pkl','wb'))
    from collections import Counter
    for r in range(4):
        c=Counter((e[0], e[4][0] if e[0]=='alloc' else '') for e in allev[r])
        print(r,dict(c))

def add_step_cat(r, ev):
    # optimizer-step flatten of owned grads (about 6.26 MB) on the compute stream, freed after the step's final copy
    recs=load(r)
    out=list(ev)
    inStep=False
    for i,d in enumerate(recs):
        if d['type']=='op' and d['stream']==7 and d['name']=='aten::cat':
            # the step cat follows aten::div after linalg_vector_norm (outside backward)
            if recs[i-1].get('name')=='aten::div':
                out.append(('alloc',d['t_submit_us'],('STEP',i),6262272,('STEP',i),d))
                # free after the following copy_ on s7
                j=i+1
                while not (recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::copy_'): j+=1
                out.append(('free',recs[j]['t_submit_us']+1,('STEP',i)))
    out.sort(key=lambda e:e[1])
    return out
