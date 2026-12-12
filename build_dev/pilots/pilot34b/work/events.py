# Build per-rank list of S-size allocator events from the trace.
import json, pickle
from parse import load, segment, pushes
res=pickle.load(open('weights.pkl','rb'))
def build(r):
    recs=load(r)
    byseq={d['seq']:d for d in recs}
    # fc ops by seq
    roles={}
    for (rr,s,b),v in res.items():
        if rr!=r: continue
        roles[v['fc2_mmw']['seq']]=('allocY',(s,b,'fc2'))
        roles[v['fc2_clone']['seq']]=('allocX',(s,b,'fc2'))
        roles[v['fc2w_push']['seq']]=('pushX',(s,b,'fc2'))
        roles[v['fc1_mmw']['seq']]=('allocY',(s,b,'fc1'))
        roles[v['fc1_clone']['seq']]=('allocX',(s,b,'fc1'))
        roles[v['fc1w_push']['seq']]=('pushX',(s,b,'fc1'))
    # flushes: s22 div_ ; find preceding copy (push) or not ; following RS on s26 ; partition copies ; REC s22 end
    ev=[]
    n=len(recs)
    i=0
    last_s22_copy_before=None
    while i<n:
        d=recs[i]
        if d['type']=='op' and d['seq'] in roles:
            kind,key=roles[d['seq']]
            ev.append(dict(kind=kind,key=key,t=d['t_submit_us'],op=d))
        if d['type']=='op' and d['stream']==22 and d['name']=='aten::div_':
            # determine whether this flush used buffer: look back to previous s22 op and wait records
            j=i-1
            prev_s22=None
            while j>=0:
                e=recs[j]
                if e['type']=='op' and e['stream']==22: prev_s22=e; break
                j-=1
            # if previous s22 op is cat -> multi-param (buffer used). if copy_ (push) -> single copied param -> buffer used
            # if previous s22 op is a partition copy of previous flush and there was a WAIT s22 after it with no copy -> not copied
            used = True
            if prev_s22['name']=='aten::copy_':
                # check if a REC s22 (param_reduce_event) lies between prev_s22 and div -> then no push copy in between -> not copied
                for k in range(j+1,i):
                    e=recs[k]
                    if e['type']=='event_record' and e['stream']==22 and e['event']!=223: used=False
            # find RS and end REC
            k=i+1; rs=None; last=None
            while k<n:
                e=recs[k]
                if e['type']=='op' and e['stream']==26 and rs is None: rs=e
                if e['type']=='op' and e['stream']==22: last=e
                if e['type']=='event_record' and e['stream']==22 and e['event']!=223: break
                k+=1
            endrec=recs[k]
            done=max(last['t_end_us'], rs['t_end_us'])
            ev.append(dict(kind='flush',used=used,t=endrec['t_us'],done=done,div=d,rs=rs,endseq=endrec['seq']))
            i=k
        i+=1
    ev.sort(key=lambda e:(e['t']))
    return ev
if __name__=='__main__':
    allev={r:build(r) for r in range(4)}
    pickle.dump(allev,open('events.pkl','wb'))
    for r in range(4):
        ev=allev[r]
        print(r,len(ev),sum(1 for e in ev if e['kind']=='flush'),sum(1 for e in ev if e['kind']=='flush' and not e['used']))
