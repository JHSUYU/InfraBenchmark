import json,sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
from pushes import load,steps,pushes
from names import push_names
from qlogic import simulate
NAMES=push_names()
ACTS=simulate()
FREE_AFTER_HOOK=True
S_FC=1146880; S_IN=1228800; S_TOK=1310720; S_N=1146880; S_FLAT=6262080

def extract(r):
    """host-ordered list of allocator actions for s7 large pool, plus copy info"""
    recs=load(r)
    st=steps(recs)
    out=[]   # (host_t, kind, name, size, extra)
    copies={}  # (step,name) -> (start,end, submit)
    for k,(a,b) in enumerate(st):
        ops=[(i,recs[i]) for i in range(a,b)]
        nll=[i for i,x in ops if x['type']=='op' and x['name']=='aten::nll_loss_backward'][0]
        # end of backward: first sync_stream 22 after nll
        endb=[i for i,x in ops if i>nll and x['type']=='sync_stream' and x['stream']==22][0]
        s7=lambda i0,i1:[i for i in range(i0,i1) if recs[i]['type']=='op' and recs[i]['stream']==7]
        # step0 forward tok gather
        if k==0:
            c680=[i for i in range(a,nll) if recs[i]['type']=='op' and recs[i]['stream']==7 and recs[i]['name']=='aten::copy_']
            if c680:
                i0=c680[0]; out.append((recs[i0]['t_submit_us']-1,'alloc','s0flat',S_TOK,(recs[i0]['t_start_us'],recs[i0]['t_end_us'])))
                # nccl writes flat
                ag=[i for i in range(i0,nll) if recs[i]['type']=='op' and recs[i]['name'].startswith('nccl::all_gather')][0]
                i1=c680[1]; out.append((recs[i1]['t_submit_us']-1,'alloc','s0rep',S_TOK,(recs[i1]['t_start_us'],recs[c680[-1]]['t_end_us'])))
                out.append((recs[c680[-1]]['t_submit_us']+1,'free','s0flat',0,None))
                mean=[i for i in range(c680[-1],nll) if recs[i]['type']=='op' and recs[i]['name']=='aten::mean'][0]
                out.append((recs[mean]['t_submit_us'],'free','s0rep',0,None))
        mms=[i for i in s7(nll,endb) if recs[i]['name']=='aten::mm']
        gt=mms[1]
        out.append((recs[gt]['t_submit_us'],'alloc',f'{k}:Gtok',S_TOK,(recs[gt]['t_start_us'],recs[gt]['t_end_us'])))
        ps=pushes(recs,nll,endb)
        assert len(ps)==82,(r,k,len(ps))
        for n,(i,j,opn) in enumerate(ps):
            nm=NAMES[n]
            if nm.endswith('fc2.weight') or nm.endswith('fc1.weight'):
                g=[x for x in s7(nll,i) if recs[x]['name']=='aten::mm'][-1]
                out.append((recs[g]['t_submit_us'],'alloc',f'{k}:{nm}',S_FC,(recs[g]['t_start_us'],recs[g]['t_end_us'])))
                assert opn=='aten::copy_'
                if not FREE_AFTER_HOOK:
                    out.append((recs[j]['t_submit_us']+0.5,'free',f'{k}:{nm}',0,None))
                copies[(k,nm)]=(recs[j]['t_start_us'],recs[j]['t_end_us'],recs[j]['t_submit_us'])
            if nm.endswith('in_proj_weight'):
                cats=[x for x in s7(nll,i) if recs[x]['name']=='aten::cat']
                g=max(cats[-2:],key=lambda x:recs[x]['t_end_us']-recs[x]['t_start_us'])
                out.append((recs[g]['t_submit_us'],'alloc',f'{k}:{nm}',S_IN,(recs[g]['t_start_us'],recs[g]['t_end_us'])))
            if nm=='tok.weight':
                e=[x for x in s7(nll,i) if recs[x]['name']=='aten::embedding_dense_backward'][-1]
                ad=[x for x in s7(e,i) if recs[x]['name']=='aten::add'][0]
                out.append((recs[e]['t_submit_us'],'alloc',f'{k}:E',S_TOK,(recs[e]['t_start_us'],recs[e]['t_end_us'])))
                out.append((recs[ad]['t_submit_us'],'alloc',f'{k}:T',S_TOK,(recs[ad]['t_start_us'],recs[ad]['t_end_us'])))
                out.append((recs[ad]['t_submit_us']+0.5,'free',f'{k}:Gtok',0,None))
                out.append((recs[ad]['t_submit_us']+0.6,'free',f'{k}:E',0,None))
        # flushes
        rss=[i for i in range(nll,endb) if recs[i]['type']=='op' and recs[i]['name']=='nccl::reduce_scatter_tensor']
        fl=[x for x in ACTS if x[0]=='flush']
        assert len(rss)==len(fl)==38,(len(rss),len(fl))
        for (_,params,used,kind),ri in zip(fl,rss):
            # find event_record s22 after RS (param reduce event)
            m=ri+1
            while not (recs[m]['type']=='event_record' and recs[m]['stream']==22): m+=1
            last22=[x for x in range(nll,m) if recs[x]['type']=='op' and recs[x]['stream']==22][-1]
            comp=recs[last22]['t_end_us']
            th=recs[m]['t_us']
            if FREE_AFTER_HOOK and kind=='post' and (params[0].endswith('fc1.weight') or params[0].endswith('fc2.weight')):
                out.append((th+0.3,'free',f'{k}:{params[0]}',0,None))
            if used:
                out.append((th,'alloc',f'{k}:N@{params[0]}',S_N,None))
                out.append((th+0.1,'dfree','BUCKET',0,comp))
            else:
                # unpacked param: its grad freed deferred
                p=params[0]
                nm = f'{k}:T' if p=='tok.weight' else f'{k}:{p}'
                out.append((th-0.1,'dfree',nm,0,comp))
        # step flatten
        fa=[i for i in range(endb,b) if recs[i]['type']=='op' and recs[i]['name']=='aten::_foreach_add_'][0]
        fc=[i for i in range(endb,fa) if recs[i]['type']=='op' and recs[i]['stream']==7 and recs[i]['name']=='aten::cat'][-1]
        cp=[i for i in range(fa,b) if recs[i]['type']=='op' and recs[i]['stream']==7 and recs[i]['name']=='aten::copy_'][0]
        out.append((recs[fc]['t_submit_us'],'alloc',f'{k}:flat',S_FLAT,(recs[fc]['t_start_us'],recs[fc]['t_end_us'])))
        out.append((recs[cp]['t_submit_us']+1,'free',f'{k}:flat',0,None))
    out.sort(key=lambda x:x[0])
    return out,copies
if __name__=='__main__':
    o,c=extract(int(sys.argv[1]))
    for x in o[:60]: print(x)
    print(len(o))
