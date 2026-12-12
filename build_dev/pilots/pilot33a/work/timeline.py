from match import *
L,P,T=1146880,1228800,1310720
FSZ=6262272
def s7_writers(seg_bw):
    ops=[d for d in seg_bw if d['type']=='op' and d['stream']==7]
    names=[d['name'].replace('aten::','') for d in ops]
    W={}
    assert names[0]=='nll_loss_backward' and names[1]=='_log_softmax_backward_data'
    W['Gtok']=ops[3]
    # blocks: find gelu_backward indices
    g=[i for i,n in enumerate(names) if n=='gelu_backward']
    assert len(g)==6
    for j,gi in enumerate(g):
        k=5-j
        assert names[gi-3:gi]==['mm','mm','sum'] and names[gi+1:gi+4]==['mm','mm','sum'],names[gi-3:gi+4]
        W[f'G_fc2_{k}']=ops[gi-2]
        W[f'G_fc1_{k}']=ops[gi+2]
        c=[i for i in range(gi,len(names)) if names[i]=='cat'][0]
        assert names[c+1]=='cat'
        W[f'G_inproj_{k}']=ops[c]
    e=names.index('embedding_dense_backward')
    W['E']=ops[e]; assert names[e+1]=='add'; W['S']=ops[e+1]
    return W
def step_cat(seg_after):
    c=[d for d in seg_after if d['type']=='op' and d['stream']==7 and d['name']=='aten::cat']
    assert len(c)==1
    f=[d for d in seg_after if d['type']=='op' and d['stream']==7 and d['name']=='aten::_foreach_add_'][0]
    return c[0],f
def build(r):
    recs=load(r)
    out=[]
    for s,(a,b) in enumerate(steps(recs)):
        seg,i0,i1=backward_seg(recs,a,b)
        bw=seg[i0:i1+1]
        acts=match(bw)
        W=s7_writers(bw)
        cat,fa=step_cat(seg[i1:])
        ev=[]  # (time, order, kind, payload)
        o=[0]
        def add(t,kind,**kw):
            o[0]+=1; ev.append((t,o[0],kind,kw))
        for nm,op in W.items():
            sz={'Gtok':T,'E':T,'S':T}.get(nm, L if nm.startswith('G_fc') else P)
            add(op['t_submit_us'],'alloc',name=nm,size=sz,writer=op)
        # Gtok and E freed right after S alloc
        add(W['S']['t_submit_us']+0.01,'free',name='Gtok')
        add(W['S']['t_submit_us']+0.02,'free',name='E')
        victims={}
        for idx,x in enumerate(acts):
            if x['kind']=='push' and x['copied'] and (x['name'].endswith('fc1.weight') or x['name'].endswith('fc2.weight')):
                k=x['name'].split('.')[1]; which='fc1' if 'fc1' in x['name'] else 'fc2'
                victims[f'G_{which}_{k}']=x['copy']
            if x['kind']=='flush':
                t=x['ev']['t_us']; comp=max(c['t_end_us'] for c in x['pcopies'])
                if x['used']:
                    add(t+0.001,'allocN',size=L)
                    add(t+0.002,'dfreeN',comp=comp)
                else:
                    nm=x['names'][0]
                    if 'in_proj' in nm: add(t+0.002,'dfree',name='G_inproj_'+nm.split('.')[1],comp=comp)
                    else: add(t+0.002,'dfree',name='S',comp=comp)
                # end of hook for fc weights: after the single-tensor flush of that weight
                if len(x['names'])==1 and (x['names'][0].endswith('fc1.weight') or x['names'][0].endswith('fc2.weight')):
                    nm=x['names'][0]; k=nm.split('.')[1]; which='fc1' if 'fc1' in nm else 'fc2'
                    add(t+0.003,'free',name=f'G_{which}_{k}')
        ev.sort(key=lambda e:(e[0],e[1]))
        out.append(dict(step=s,events=ev,victims=victims,cat=cat,fa=fa,W=W,acts=acts))
    return out
