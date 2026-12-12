"""Build the sequence of large-pool (>1MiB) allocator actions on the compute stream (s7) for one rank."""
import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot35a/work')
from parse import *
FB=286720*4; WIN=307200*4; TOK=327680*4; FLAT=1565520*4
def is_wmm(d):
    k=d['kernels'][0] if d['kernels'] else ''
    return d['name']=='aten::mm' and (k.endswith('_nt') or 'TN' in k or k.endswith('_nt_vec') or '_tn' in k)

def s22_ready(L, seq):
    """GPU time at which all s22 work issued before record seq is complete (incl. pending waits)."""
    t=0
    for d in L[seq::-1]:
        if d['type']=='op' and d['stream']==22:
            t=d['t_end_us']; break
    return t

def htime(d):
    return d['t_submit_us'] if d['type']=='op' else d['t_us']
def win_op(L,d):
    return (htime(L[d['seq']-1]), d['t_submit_us'])
def build(r):
    L=load(r); m,fa=step_regions(L)
    ev=[]   # (host_time, kind, name, size, info)
    cnt=[0]
    def nm(base):
        cnt[0]+=1; return f'{base}#{cnt[0]}'
    curF=None
    for s in range(8):
        st,en=m[s],fa[s]
        # buf_0
        t0=L[st]['t_submit_us']+1
        b=nm(f'F_s{s}_buf0'); ev.append((t0,'alloc',b,FB,{'writer':None,'kind':'F'}))
        if curF: ev.append((t0+0.1,'free',curF,None,{}))
        curF=b
        out=parse_backward(L,st,en)
        # T1: LM head grad weight mm
        nllb=[d for d in L[st:en] if d['type']=='op' and d['name']=='aten::nll_loss_backward'][0]
        t1=[d for d in L[nllb['seq']:en] if d['type']=='op' and d['stream']==7 and d['name']=='aten::mm'][1]
        T1=nm(f'T1_s{s}'); ev.append((t1['t_submit_us']-1,'alloc',T1,TOK,{'writer':t1,'kind':'T','win':win_op(L,t1)}))
        live={}   # param -> (Gname, Mname)
        i=0
        toks=out
        pending_M=None
        while i<len(toks):
            tok,d,x=toks[i]
            k=tok[0]
            if k=='push':
                p=tok[1]
                if numel(p)==286720:
                    # M = last wmm before push, G = last s7 copy_ before push
                    prev=[o for o in L[st:d['seq']] if o['type']=='op' and o['stream']==7]
                    G=[o for o in prev if o['name']=='aten::copy_'][-1]
                    M=[o for o in prev if o['name']=='aten::mm' and o['seq']<G['seq']][-1]
                    Mn=nm(f'M_s{s}_{p}'); Gn=nm(f'G_s{s}_{p}')
                    ev.append((M['t_submit_us']-1,'alloc',Mn,FB,{'writer':M,'kind':'M','win':win_op(L,M)}))
                    ev.append((G['t_submit_us']-1,'alloc',Gn,FB,{'writer':G,'kind':'G','win':win_op(L,G)}))
                    live[p]=(Gn,Mn); pending_M=Mn
                elif p=='tok.weight' or p.endswith('in_proj_weight'):
                    prev=[o for o in L[st:d['seq']] if o['type']=='op' and o['stream']==7]
                    if p=='tok.weight':
                        emb=[o for o in prev if o['name']=='aten::embedding_dense_backward'][-1]
                        add=[o for o in prev if o['name']=='aten::add' and o['seq']>emb['seq']][0]
                        cp=[o for o in prev if o['name']=='aten::copy_' and o['seq']>add['seq']][0]
                        T2=nm(f'T2_s{s}'); T3=nm(f'T3_s{s}'); Gt=nm(f'Gtok_s{s}')
                        ev.append((emb['t_submit_us']-1,'alloc',T2,TOK,{'writer':emb,'kind':'T','win':win_op(L,emb)}))
                        ev.append((add['t_submit_us']-1,'alloc',T3,TOK,{'writer':add,'kind':'T','win':win_op(L,add)}))
                        ev.append((add['t_submit_us']+0.5,'free',T1,None,{}))
                        ev.append((add['t_submit_us']+0.6,'free',T2,None,{}))
                        ev.append((cp['t_submit_us']-1,'alloc',Gt,TOK,{'writer':cp,'kind':'Gt','win':win_op(L,cp)}))
                        live[p]=(Gt,T3)
                    else:
                        cat=[o for o in prev if o['name']=='aten::cat'][-1]
                        Wn=nm(f'W_s{s}_{p}')
                        ev.append((cat['t_submit_us']-1,'alloc',Wn,WIN,{'writer':cat,'kind':'W','win':win_op(L,cat)}))
                        live[p]=(Wn,None)
            elif k=='qcopy':
                p=tok[1]
                if numel(p)==286720:
                    Gn,Mn=live[p]
                    ev.append((d['t_submit_us']+0.5,'free',Gn,None,{'bug':True,'reader':d,'param':p,'step':s}))
            elif k=='pcopy':
                p=tok[1]
                last = (i+1>=len(toks)) or toks[i+1][0][0]!='pcopy'
                if p in live and (p=='tok.weight' or p.endswith('in_proj_weight')):
                    Gn,Tn=live[p]
                    ev.append((d['t_submit_us']+0.5,'dfree',Gn,None,{'ready':d['t_end_us']}))
                if last:
                    # end of flush: was the buffer used?
                    # find the flush's params: collect pcopies backwards
                    j=i; ps=[]
                    while j>=0 and toks[j][0][0]=='pcopy': ps.append(toks[j][0][1]); j-=1
                    used=any(numel(q)<=286720 for q in ps)
                    # host time right after the flush: the reduce-event record on s22 that follows the last pcopy
                    er=[x for x in L[d['seq']+1:d['seq']+6] if x['type']=='event_record' and x['stream']==22]
                    tflush=(er[0]['t_us'] if er else d['t_submit_us'])+0.5
                    fwin=(tflush, htime(L[(er[0]['seq'] if er else d['seq'])+1]))
                    if used:
                        tt=tflush
                        nf=nm(f'F_s{s}'); ev.append((tt,'alloc',nf,FB,{'writer':None,'kind':'F','win':fwin}))
                        ev.append((tt+0.1,'dfree',curF,None,{'ready':d['t_end_us']}))
                        curF=nf
                    # hook end -> free M of fc weight flushed alone
                    if len(ps)==1 and numel(ps[0])==286720:
                        Gn,Mn=live[ps[0]]
                        ev.append((tflush+0.3,'free',Mn,None,{}))
                    if 'tok.weight' in ps:
                        Gt,T3=live['tok.weight']
                        ev.append((tflush+0.3,'free',T3,None,{}))
            i+=1
        # optimizer step flatten cat
        seg=[d for d in L[fa[s]-10:fa[s]+3] if d['type']=='op' and d['stream']==7]
        cat=[d for d in seg if d['name']=='aten::cat' and d['seq']<fa[s]][-1]
        cp=[d for d in seg if d['name']=='aten::copy_' and d['seq']>fa[s]][0]
        c=nm(f'Step_s{s}')
        ev.append((cat['t_submit_us']-1,'alloc',c,FLAT,{'writer':cat,'kind':'S'}))
        ev.append((cp['t_submit_us']+1,'free',c,None,{}))
    ev.sort(key=lambda e:e[0])
    return L,ev
if __name__=='__main__':
    L,ev=build(int(sys.argv[1]))
    from collections import Counter
    print(len(ev), Counter(e[1] for e in ev))
    for e in ev[:60]: print(e[0],e[1],e[2],e[3])
