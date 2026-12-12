from parse import *
CH=286720
SIZE={}
def numel(n):
    if n.endswith('fc1.weight') or n.endswith('fc2.weight'): return 286720
    if n.endswith('in_proj_weight'): return 307200
    if n=='tok.weight': return 327680
    if n.endswith('out_proj.weight'): return 102400
    if n.endswith('in_proj_bias'): return 960
    if n.endswith('fc1.bias'): return 896
    if n=='out_bias': return 1024
    if n=='pos': return 10240
    return 320
def queue_sim():
    """returns list of actions per push index: list of ('flush', [names]) and ('push', name, packed)"""
    acts=[]; q=[]; qn=0
    for i,n in enumerate(NAMES):
        a=[]
        m=numel(n)
        if qn+m>CH and qn>0:
            a.append(('flush',list(q))); q=[]; qn=0
        packed = qn+m<=CH
        a.append(('push',n,packed)); q.append(n); qn+=m
        if qn>=CH:
            a.append(('flush',list(q))); q=[]; qn=0
        acts.append(a)
    return acts, q
ACTS,REM=queue_sim()
def trace_flushes(R):
    """list of flushes in trace: dict(div=op, rs=op, copies=[ops], end_rec=record, done=t_end of last copy)"""
    F=[]
    n=len(R)
    i=0
    for idx,r in enumerate(R):
        if r['type']=='op' and r['stream']==26 and r['name']=='nccl::reduce_scatter_tensor':
            # find following s22 copies until event_record on s22
            copies=[]; endrec=None
            for j in range(idx+1,n):
                x=R[j]
                if x['type']=='op' and x['stream']==22 and x['name']=='aten::copy_': copies.append(x)
                if x['type']=='event_record' and x['stream']==22 and copies:
                    endrec=x; break
            F.append({'rs':r,'copies':copies,'end_rec':endrec,'done':copies[-1]['t_end_us']})
    return F
if __name__=='__main__':
    nfl=sum(1 for a in ACTS for x in a if x[0]=='flush')
    print('flushes per step from sim',nfl,'remaining',REM)
    for rank in range(4):
        R,P,S=parse(rank)
        F=trace_flushes(R)
        print(rank,len(F))

def sim_flush_list():
    L=[]
    for i,a in enumerate(ACTS):
        for x in a:
            if x[0]=='flush': L.append((i,x[1]))
    return L
FL=sim_flush_list()
def check():
    for rank in range(4):
        R,P,S=parse(rank)
        F=trace_flushes(R)
        bad=0
        for s in range(8):
            for j,(i,names) in enumerate(FL):
                tf=F[s*38+j]
                if len(tf['copies'])!=len(names): bad+=1
        print('rank',rank,'mismatches',bad)
if __name__=='__main__':
    check()
