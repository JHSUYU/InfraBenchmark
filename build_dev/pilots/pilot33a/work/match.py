from actions import *
def backward_seg(recs, a, b):
    seg=recs[a:b]
    i0=[i for i,d in enumerate(seg) if d['type']=='op' and d['name']=='aten::nll_loss_backward'][0]
    i1=[i for i,d in enumerate(seg) if d['type']=='sync_stream' and d['stream']==22][0]
    return seg, i0, i1
def tokenize(seg):
    toks=[]
    s7ev={}
    s26waits=set(d['event'] for d in seg if d['type']=='event_wait' and d['stream']==26)
    for d in seg:
        t=d['type']
        if t=='event_record' and d['stream']==7:
            s7ev[d['event']]=d
        elif t=='event_wait' and d['stream']==22 and d['event'] in s7ev:
            toks.append(('W',s7ev.pop(d['event']),d))
        elif t=='op' and d['stream']==22:
            m={'aten::copy_':'C','aten::cat':'K','aten::div_':'D'}[d['name']]
            toks.append((m,d))
        elif t=='op' and d['stream']==26 and d['name']=='nccl::reduce_scatter_tensor':
            toks.append(('R',d))
        elif t=='event_record' and d['stream']==22 and d['event']!=223:
            toks.append(('E',d))
    return toks
def match(seg):
    toks=tokenize(seg)
    acts=program()
    out=[]; p=0
    for a in acts:
        if a[0]=='push':
            assert toks[p][0]=='W',(a,toks[p]); w=toks[p]; p+=1
            cp=None
            if a[2]:
                assert toks[p][0]=='C',(a,toks[p]); cp=toks[p][1]; p+=1
            out.append(dict(kind='push',name=a[1],copied=a[2],rec7=w[1],wait=w[2],copy=cp))
        else:
            cat=None
            if toks[p][0]=='K': cat=toks[p][1]; p+=1
            assert toks[p][0]=='D',(a,toks[p]); div=toks[p][1]; p+=1
            assert toks[p][0]=='R',(a,toks[p]); rs=toks[p][1]; p+=1
            cps=[]
            for _ in a[1]:
                assert toks[p][0]=='C',(a,toks[p]); cps.append(toks[p][1]); p+=1
            assert toks[p][0]=='E',(a,toks[p]); ev=toks[p][1]; p+=1
            out.append(dict(kind='flush',names=a[1],used=a[2],cat=cat,div=div,rs=rs,pcopies=cps,ev=ev))
    assert p==len(toks),(p,len(toks),toks[p:p+5])
    return out
if __name__=='__main__':
    for r in range(4):
        recs=load(r)
        for s,(a,b) in enumerate(steps(recs)):
            seg,i0,i1=backward_seg(recs,a,b)
            out=match(seg[i0:i1+1])
            ncat=sum(1 for o in out if o['kind']=='flush' and o['cat'])
            print(r,s,len(out),'cats',ncat)
