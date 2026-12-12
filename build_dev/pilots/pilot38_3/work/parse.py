import json
from model_order import flushes, prefetch_list, owned, owners, size, part
FL=flushes()
def load(r):
    return [json.loads(l) for l in open('../app/trace/rank%d.jsonl'%r)]
def segment(r):
    recs=load(r)
    starts=[i for i,d in enumerate(recs) if d['type']=='event_wait' and d['stream']==22]
    assert len(starts)==18,len(starts)
    segs=[]
    for k,s in enumerate(starts):
        e=starts[k+1] if k+1<18 else len(recs)
        segs.append(recs[s:e])
    return recs,starts,segs
def analyze(r,verbose=False):
    recs,starts,segs=segment(r)
    out=[]  # per backward: dict
    for k,seg in enumerate(segs):
        step,micro=k//3,k%3
        msid = micro+1 if step==0 else micro
        boundary = micro==2
        # prefetch: s22 copies before first s7 op after start
        pre=[]
        i=1
        while i<len(seg) and not (seg[i]['type']=='op' and seg[i]['stream']==7):
            if seg[i]['type']=='op' and seg[i]['stream']==22: pre.append(seg[i])
            i+=1
        exp_pre = prefetch_list(r) if (msid>0 and not (step==0 and micro==0)) else []
        assert len(pre)==len(exp_pre),(r,k,len(pre),len(exp_pre))
        # flushes: split at div_ s18
        divs=[j for j,d in enumerate(seg) if d['type']=='op' and d['stream']==18 and d['name']=='aten::div_']
        assert len(divs)==10,(r,k,len(divs))
        fl=[]
        for f in range(10):
            a=divs[f]; b=divs[f+1] if f<9 else len(seg)
            part_=seg[a:b]
            h2d=[d for d in part_ if d['type']=='op' and d['stream']==22]
            add=[d for d in part_ if d['type']=='op' and d['stream']==18 and d['name']=='aten::add_']
            d2h=[d for d in part_ if d['type']=='op' and d['stream']==18 and d['kernels']==['Memcpy DtoH']]
            own=[x for x in FL[f] if r in owners(x)]
            pf=set(exp_pre)
            exp_h2d=[x for x in own if x not in pf] if msid>0 else []
            exp_add=own if msid>0 else []
            assert len(h2d)==len(exp_h2d),(r,k,f,len(h2d),exp_h2d)
            assert len(add)==len(exp_add),(r,k,f,len(add),exp_add)
            assert len(d2h)==len(own),(r,k,f,len(d2h),own)
            fl.append(dict(own=own,h2d=list(zip(exp_h2d,h2d)),add=list(zip(exp_add,add)),d2h=list(zip(own,d2h)),recs=part_))
        out.append(dict(step=step,micro=micro,msid=msid,pre=list(zip(exp_pre,pre)),flushes=fl,seg=seg))
    return out
if __name__=='__main__':
    for r in range(4):
        a=analyze(r)
        print('rank',r,'ok')
