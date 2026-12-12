import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot34a/work')
from parse import *
import math
C=286720
NUMEL={'tok.weight':327680,'pos':10240,'out_bias':1024,'ln_f.weight':320,'ln_f.bias':320}
for k in range(6):
    b=f'blocks.{k}.'
    NUMEL.update({b+'ln1.weight':320,b+'ln1.bias':320,b+'attn.in_proj_weight':307200,b+'attn.in_proj_bias':960,
                  b+'attn.out_proj.weight':102400,b+'attn.out_proj.bias':320,b+'ln2.weight':320,b+'ln2.bias':320,
                  b+'fc1.weight':286720,b+'fc1.bias':896,b+'fc2.weight':286720,b+'fc2.bias':320})
    if k>0: NUMEL[b+'sink']=320
assert len(NUMEL)==82
SGP=sum(math.ceil(n/4) for n in NUMEL.values())*4
SZ={'M':1146880,'C':1146880,'B':1146880,'G':1228800,'T':1310720,'SGP':SGP}

def is_op(d,stream=None,name=None):
    return d['type']=='op' and (stream is None or d['stream']==stream) and (name is None or d['name']==name)

def extract(step, si):
    """Return list of actions (t, kind, args) in host order for large s7 allocations; plus info about copies.
    kinds: ('alloc', tag, size), ('free', tag), ('dfree', tag, completion_time)"""
    acts=[]
    info={}
    a=analyze_step(step)
    # s22 op list with seq order index
    idx_of={d['seq']:i for i,d in enumerate(step)}
    def last_s22_end_before(i):
        for j in range(i-1,-1,-1):
            d=step[j]
            if is_op(d,22): return d['t_end_us']
        return 0.0
    # backward start
    ib=[i for i,d in enumerate(step) if is_op(d,7,'aten::nll_loss_backward')][0]
    # T_out: 2nd mm after _log_softmax_backward_data
    il=[i for i in range(ib,len(step)) if is_op(step[i],7,'aten::_log_softmax_backward_data')][0]
    mms=[i for i in range(il,len(step)) if is_op(step[i],7,'aten::mm')][:2]
    acts.append((step[mms[1]]['t_submit_us'],'alloc','T_out','T',step[mms[1]]))
    # walk pushes
    q=[]  # names in queue
    bufn=[0]
    acts_flush=[]
    cur_buf=['B_init']
    pos=[0]
    P=[x['widx'] for x in a]
    def find_flush_after(i):
        """find flush s22 ops after trace index i: returns (end_index_of_param_event_record, last_partition_copy_index)"""
        # find next reduce_scatter on s26 after i
        j=i
        while not is_op(step[j],26,'nccl::reduce_scatter_tensor'): j+=1
        # after it: waits22, partition copies (s22 copy_) until records22 (event_record on 22 not ev223)
        k=j+1
        lastcopy=None
        while True:
            d=step[k]
            if is_op(d,22,'aten::copy_'): lastcopy=k
            if d['type']=='event_record' and d['stream']==22 and lastcopy is not None:
                return k,lastcopy
            k+=1
    def do_flush(after_i, tag):
        used=any(NUMEL[n]<=C for n in q)
        k,lc=find_flush_after(after_i)
        t=step[k]['t_us']
        comp=step[lc]['t_end_us']
        bigs=[n for n in q if NUMEL[n]>C]
        for n in bigs:
            # big grad freed deferred at partition copy
            acts.append((step[lc]['t_submit_us']+0.5,'dfree','grad:'+n,comp))
        if used:
            bufn[0]+=1
            newb=f'B{si}_{bufn[0]}'
            acts.append((t+0.1,'alloc',newb,'B',None))
            acts.append((t+0.2,'dfree',cur_buf[0],comp))
            cur_buf[0]=newb
        q.clear()
        return k
    blocks_done=set()
    for n_i,x in enumerate(a):
        name=x['name']; n=NUMEL[name]; wi=x['widx']
        # compute allocs for large grads before their push
        if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
            # group: last copy_ s7 and 2nd mm before wi
            j=wi
            while not is_op(step[j],7,'aten::copy_'): j-=1
            cpy=j
            j=cpy
            while not is_op(step[j],7,'aten::sum'): j-=1
            j-=1
            assert is_op(step[j],7,'aten::mm'), step[j]
            mm2=j
            tagM='M:'+name; tagC='grad:'+name
            acts.append((step[mm2]['t_submit_us'],'alloc',tagM,'M',step[mm2]))
            acts.append((step[cpy]['t_submit_us'],'alloc',tagC,'C',step[cpy]))
            info[name]={'mm':step[mm2],'cp':step[cpy]}
        if name.endswith('in_proj_weight'):
            j=wi
            while not is_op(step[j],7,'aten::cat'): j-=1
            acts.append((step[j]['t_submit_us'],'alloc','grad:'+name,'G',step[j]))
            info[name]={'cat':step[j]}
        if name=='tok.weight':
            j=wi
            while not is_op(step[j],7,'aten::embedding_dense_backward'): j-=1
            ie=j
            iadd=ie+1
            while not is_op(step[iadd],7,'aten::add'): iadd+=1
            icp=iadd+1
            while not is_op(step[icp],7,'aten::copy_'): icp+=1
            acts.append((step[ie]['t_submit_us'],'alloc','T_emb','T',step[ie]))
            acts.append((step[iadd]['t_submit_us'],'alloc','T_sum','T',step[iadd]))
            acts.append((step[iadd]['t_submit_us']+0.5,'free','T_out'))
            acts.append((step[iadd]['t_submit_us']+0.6,'free','T_emb'))
            acts.append((step[icp]['t_submit_us'],'alloc','grad:tok.weight','T',step[icp]))
        # push logic
        qn=sum(NUMEL[m] for m in q)
        last=wi
        if qn+n>C and qn>0:
            # flush before: its s22 ops come before the wait wi
            # find the flush start: search backward from wi for the reduce_scatter preceding
            j=wi
            while not is_op(step[j],26,'nccl::reduce_scatter_tensor'): j-=1
            # go back to before its cat/div_
            j0=j-1
            while not (is_op(step[j0],22,'aten::div_')): j0-=1
            do_flush(j0, 'before')
        q.append(name)
        if x['copy']:
            j,c=x['copy']
            info.setdefault(name,{})['copy']=c
            if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
                acts.append((c['t_submit_us']+0.5,'free','grad:'+name))
            last=j
        qn=sum(NUMEL[m] for m in q)
        if qn>=C:
            k=do_flush(last,'after')
            last=k
        # free M after hook
        if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
            acts.append((step[last]['t_us' if 't_us' in step[last] else 't_submit_us']+0.7,'free','M:'+name))
        if name=='tok.weight':
            acts.append((step[last]['t_us' if 't_us' in step[last] else 't_submit_us']+0.8,'free','T_sum'))
    # step: single_grad_partition
    isync=[i for i,d in enumerate(step) if d['type']=='sync_stream' and d['stream']==22][-1]
    icat=[i for i in range(isync,len(step)) if is_op(step[i],7,'aten::cat')][0]
    ifa=[i for i in range(icat,len(step)) if is_op(step[i],7,'aten::_foreach_add_')][0]
    icp=[i for i in range(ifa,len(step)) if is_op(step[i],7,'aten::copy_')][0]
    acts.append((step[icat]['t_submit_us'],'alloc','SGP','SGP',step[icat]))
    acts.append((step[icp]['t_submit_us']+1,'free','SGP'))
    acts.sort(key=lambda z:z[0])
    for z in acts:
        pass
    return acts, info, cur_buf[0]
