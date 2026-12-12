import sys; sys.path.insert(0,'.')
from label import load, steps, labeled
from events import flushes, step_events
EPS=0.001
SZ_FC=1146880; SZ_IP=1228800; SZ_TOK=1310720; SZ_F=6262080

def s7ops_before(recs, idx, lo, n):
    out=[]; k=idx-1
    while k>=lo and len(out)<n:
        x=recs[k]
        if x['type']=='op' and x['stream']==7: out.append(k)
        k-=1
    return out  # nearest first

def build(r):
    recs=load(r); st=steps(recs)
    ev=[]  # (host_time, order, kind, args)
    order=[0]
    def add(t,kind,**kw):
        order[0]+=1; ev.append((t,order[0],kind,kw))
    reads=[]  # (G name, copy record)
    prevB=None
    for s,(lo,hi) in enumerate(st):
        lab,fl=step_events(recs,lo,hi)
        # backward start
        i_ones=[i for i in range(lo,hi) if recs[i]['type']=='op' and recs[i]['name']=='aten::ones_like'][0]
        tb=recs[i_ones]['t_submit_us']-1
        B=f's{s}_B0'
        add(tb,'alloc',name=B,size=SZ_FC,writer=None)
        if prevB: add(tb+EPS,'free',name=prevB)
        curB=B; nb=0
        # Ttok
        i_lsb=[i for i in range(lo,hi) if recs[i]['type']=='op' and recs[i]['name']=='aten::_log_softmax_backward_data'][0]
        mms=[i for i in range(i_lsb,hi) if recs[i]['type']=='op' and recs[i]['stream']==7 and recs[i]['name']=='aten::mm'][:2]
        add(recs[mms[1]]['t_submit_us'],'alloc',name=f's{s}_Ttok',size=SZ_TOK,writer=mms[1])
        # per push big params
        bigpush={}
        for q in lab:
            n=q['name']
            if n.endswith('fc1.weight') or n.endswith('fc2.weight'):
                cp_i, sum_i, mm_i = s7ops_before(recs,q['rec'],lo,3)
                assert recs[cp_i]['name']=='aten::copy_' and recs[mm_i]['name']=='aten::mm', (r,s,n)
                add(recs[mm_i]['t_submit_us'],'alloc',name=f's{s}_T_{n}',size=SZ_FC,writer=mm_i)
                add(recs[cp_i]['t_submit_us'],'alloc',name=f's{s}_G_{n}',size=SZ_FC,writer=cp_i)
                c=recs[q['copy']]
                add(c['t_submit_us']+EPS,'free',name=f's{s}_G_{n}')
                reads.append((s,n,q['copy']))
            if n.endswith('in_proj_weight'):
                cats=[k for k in s7ops_before(recs,q['rec'],lo,12) if recs[k]['name']=='aten::cat'][:2]
                k=max(cats,key=lambda k: recs[k]['t_end_us']-recs[k]['t_start_us'])
                add(recs[k]['t_submit_us'],'alloc',name=f's{s}_Gip_{n}',size=SZ_IP,writer=k)
            if n=='tok.weight':
                i_emb=[i for i in range(lo,q['rec']) if recs[i]['type']=='op' and recs[i]['name']=='aten::embedding_dense_backward'][0]
                ops=[i for i in range(i_emb,q['rec']) if recs[i]['type']=='op' and recs[i]['stream']==7]
                assert recs[ops[1]]['name']=='aten::add' and recs[ops[2]]['name']=='aten::copy_', [recs[o]['name'] for o in ops]
                add(recs[i_emb]['t_submit_us'],'alloc',name=f's{s}_E',size=SZ_TOK,writer=i_emb)
                add(recs[ops[1]]['t_submit_us'],'alloc',name=f's{s}_S',size=SZ_TOK,writer=ops[1])
                add(recs[ops[1]]['t_submit_us']+EPS,'free',name=f's{s}_Ttok')
                add(recs[ops[1]]['t_submit_us']+2*EPS,'free',name=f's{s}_E')
                add(recs[ops[2]]['t_submit_us'],'alloc',name=f's{s}_C',size=SZ_TOK,writer=ops[2])
        # flushes
        for f in fl:
            names=[q['name'] for q in f['params']]
            last=recs[f['ops'][-1]]
            tend=recs[f['end']]['t_us']
            used = any(not(n.endswith('in_proj_weight') or n=='tok.weight') for n in names)
            if used:
                nb+=1; NB=f's{s}_B{nb}'
                add(tend+EPS,'alloc',name=NB,size=SZ_FC,writer=None)
                add(tend+2*EPS,'free_pending',name=curB,complete=last['t_end_us'])
                curB=NB
            else:
                n=names[0]
                gname = f's{s}_Gip_{n}' if n!='tok.weight' else f's{s}_C'
                add(last['t_submit_us']+EPS,'free_pending',name=gname,complete=last['t_end_us'])
            if len(names)==1 and (names[0].endswith('fc1.weight') or names[0].endswith('fc2.weight')):
                add(tend+3*EPS,'free',name=f's{s}_T_{names[0]}')
            if names==['tok.weight']:
                add(tend+3*EPS,'free',name=f's{s}_S')
        prevB=curB
        # step F
        i_sync=[i for i in range(lo,hi) if recs[i]['type']=='sync_stream' and recs[i]['stream']==22][-1]
        cat=[i for i in range(i_sync,hi) if recs[i]['type']=='op' and recs[i]['stream']==7 and recs[i]['name']=='aten::cat'][0]
        add(recs[cat]['t_submit_us'],'alloc',name=f's{s}_F',size=SZ_F,writer=cat)
        add(recs[hi]['t_submit_us']+EPS,'free',name=f's{s}_F')  # after foreach_add (index hi) ... approx
    ev.sort(key=lambda e:(e[0],e[1]))
    return recs, ev, reads

if __name__=='__main__':
    recs,ev,reads=build(int(sys.argv[1]))
    print(len(ev),len(reads))
    for e in ev[:60]: print(e[0],e[2],e[3].get('name'),e[3].get('complete',''))
