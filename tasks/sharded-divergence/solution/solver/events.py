# Build host-ordered allocator events (large pool, stream 7) for one rank
from parse import load, pushes
from names import names
N=names()
S=286720*4; I=307200*4; T=327680*4
O=((1565520*4+511)//512)*512
import os
HOLD_BUF0 = os.environ.get('HOLD_BUF0', '1') == '1'  # backward()'s local buf_0 holds the first buffer
FC=lambda n: n.endswith('fc1.weight') or n.endswith('fc2.weight')

def build(r):
    recs=load(r)
    P=pushes(recs)
    pushidx={}   # record index -> (step,k,nxt)
    for j,(i,nxt) in enumerate(P):
        pushidx[i]=(j//82, j%82, nxt)
    # mark M/G ops for fc weight pushes, I cat for in_proj, tok ops
    mark={}  # record index -> (kind, label)
    for i,(step,k,nxt) in pushidx.items():
        n=N[k]
        if FC(n):
            j=i-1
            ops=[]
            while len(ops)<4:
                x=recs[j]
                if x['type']=='op' and x['stream']==7: ops.append(j)
                j-=1
            # ops[0] should be copy_ (G), ops[1] sum, ops[2] mm (M)
            assert recs[ops[0]]['name']=='aten::copy_', (r,step,n,recs[ops[0]])
            assert recs[ops[1]]['name']=='aten::sum'
            assert recs[ops[2]]['name']=='aten::mm'
            mark[ops[0]]=('G',(step,n))
            mark[ops[2]]=('M',(step,n))
        elif n.endswith('in_proj_weight'):
            j=i-1
            while not (recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::cat'): j-=1
            mark[j]=('I',(step,n))
        elif n=='tok.weight':
            j=i-1; found=[]
            while len(found)<3:
                x=recs[j]
                if x['type']=='op' and x['stream']==7: found.append(j)
                j-=1
            assert [recs[q]['name'] for q in found]==['aten::copy_','aten::add','aten::embedding_dense_backward'], [recs[q]['name'] for q in found]
            mark[found[2]]=('Te',(step,n)); mark[found[1]]=('Ta',(step,n)); mark[found[0]]=('Tc',(step,n))
    ev=[]   # (t, kind, args)
    step=-1
    queue=[]
    curF='F0'
    fcount=[0]
    def newF():
        fcount[0]+=1; return f'F{fcount[0]}'
    last22_end=None
    buf0={}; held=[]
    after_lsb=None
    pending_post=None
    for i,x in enumerate(recs):
        t=x.get('t_submit_us', x.get('t_us'))
        if x['type']=='op' and x['stream']==22:
            last22_end=x['t_end_us']
        if x['type']=='op' and x['stream']==7:
            nm=x['name']
            if nm=='aten::ones_like':
                step+=1
                # buf_0 alloc before the loss scaling mul (previous stream-7 op)
                j=i-1
                while not (recs[j]['type']=='op' and recs[j]['stream']==7): j-=1
                tb=recs[j]['t_submit_us']-0.5
                nf=newF()
                ev.append((tb,'alloc',(nf,S,None,step)))
                ev.append((tb+0.01,'free',(curF,)))
                curF=nf
                buf0[step]=nf
                after_lsb=None
            if nm=='aten::_log_softmax_backward_data':
                after_lsb=0
            elif nm=='aten::mm' and after_lsb is not None:
                after_lsb+=1
                if after_lsb==2:
                    ev.append((t,'alloc',(f'Tm{step}',T,i,step))); after_lsb=None
            if i in mark:
                kind,(st,n)=mark[i]
                if kind=='M': ev.append((t,'alloc',(f'M:{st}:{n}',S,i,st)))
                if kind=='G': ev.append((t,'alloc',(f'G:{st}:{n}',S,i,st)))
                if kind=='I': ev.append((t,'alloc',(f'I:{st}:{n}',I,i,st)))
                if kind=='Te': ev.append((t,'alloc',(f'Te{st}',T,i,st)))
                if kind=='Ta':
                    ev.append((t,'alloc',(f'Ta{st}',T,i,st)))
                    ev.append((t+0.01,'free',(f'Tm{st}',)))
                    ev.append((t+0.02,'free',(f'Te{st}',)))
                if kind=='Tc': ev.append((t,'alloc',(f'Tc{st}',T,i,st)))
            # optimizer O
            if nm=='aten::cat':
                # optimizer flatten: next stream-7 op is mul_
                j=i+1
                while not (recs[j]['type']=='op' and recs[j]['stream']==7): j+=1
                if recs[j]['name']=='aten::mul_':
                    for h in held:   # backward() has returned: buf_0 goes
                        ev.append((t-0.02,'pfree',(h,last22_end)))
                    held.clear()
                    ev.append((t,'alloc',(f'O{step}',O,i,step)))
            if nm=='aten::copy_':
                j=i-1
                while not (recs[j]['type']=='op' and recs[j]['stream']==7): j-=1
                if recs[j]['name']=='aten::_foreach_add_':
                    ev.append((t+0.5,'free',(f'O{step}',)))
        if i in pushidx:
            st,k,nxt=pushidx[i]
            n=N[k]
            c=recs[nxt]
            packed = c['type']=='op' and c['name']=='aten::copy_' and c['stream']==22
            queue.append((n,packed))
            if packed and FC(n):
                ev.append((c['t_submit_us']+0.01,'free',(f'G:{st}:{n}',)))
        if x['type']=='event_record' and x['stream']==22 and x['event']!=223:
            # end of a flush
            fl=queue; queue=[]
            if not fl: continue
            for (n,p) in fl:
                if not p:
                    nm2 = f'I:{step}:{n}' if 'in_proj' in n else f'Tc{step}'
                    ev.append((x['t_us']-0.01,'pfree',(nm2,last22_end)))
            if any(p for (n,p) in fl):
                nf=newF()
                ev.append((x['t_us']+0.01,'alloc',(nf,S,None,step)))
                if HOLD_BUF0 and curF==buf0.get(step):
                    held.append(curF)   # backward()'s local buf_0 still holds it
                else:
                    ev.append((x['t_us']+0.02,'pfree',(curF,last22_end)))
                curF=nf
            if len(fl)==1 and FC(fl[0][0]):
                ev.append((x['t_us']+0.03,'free',(f'M:{step}:{fl[0][0]}',)))
            if len(fl)==1 and fl[0][0]=='tok.weight':
                ev.append((x['t_us']+0.03,'free',(f'Ta{step}',)))
    return recs, ev

if __name__=='__main__':
    recs,ev=build(0)
    # check sortedness
    bad=sum(1 for a,b in zip(ev,ev[1:]) if b[0]<a[0])
    print(len(ev),'unsorted pairs',bad)
    for e in ev[:80]: print(e)
