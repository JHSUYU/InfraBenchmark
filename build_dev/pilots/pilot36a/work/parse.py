import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import load
from names import push_names
NAMES=push_names()
S=286720
def numel(n):
    n=n.rstrip('?')
    if n=='out_bias': return 1024
    if n.startswith('ln_f') : return 320
    if n=='pos': return 10240
    if n=='tok.weight': return 327680
    k=n.split('.',2)[2]
    return {'fc2.weight':286720,'fc2.bias':320,'fc1.weight':286720,'fc1.bias':896,'ln2.weight':320,'ln2.bias':320,
            'attn.in_proj_weight':307200,'attn.in_proj_bias':960,'attn.out_proj.weight':102400,'attn.out_proj.bias':320,
            'sink':320,'ln1.weight':320,'ln1.bias':320}[k]
def queue_sim():
    """returns list of actions per push: (flush_before params or None, copied, flush_after params or None)"""
    q=[]; acts=[]
    for n in NAMES:
        ne=numel(n)
        fb=None
        if sum(numel(x) for x in q)+ne> S and q:
            fb=list(q); q=[]
        copied = sum(numel(x) for x in q)+ne <= S
        q.append(n)
        fa=None
        if sum(numel(x) for x in q)>=S:
            fa=list(q); q=[]
        acts.append((fb,copied,fa))
    # final flush at finish: q
    return acts,q
def parse(r):
    recs=load(r)
    n=len(recs)
    # pushes
    pushes=[]
    for i,x in enumerate(recs[:-1]):
        if x['type']=='event_record' and x['stream']==7 and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==22 and recs[i+1]['event']==x['event']:
            j=i+2
            while recs[j]['type']!='op' or recs[j]['stream']!=22: j+=1
            pushes.append(dict(idx=i,rec=x,first22=recs[j]))
    # flushes via RS
    flushes=[]
    for i,x in enumerate(recs):
        if x['type']=='op' and x['name']=='nccl::reduce_scatter_tensor':
            # find next s22 event_record after RS that comes after partition copies
            j=i+1; last22=None
            while True:
                y=recs[j]
                if y['type']=='op' and y['stream']==22: last22=y
                if y['type']=='event_record' and y['stream']==22 and last22 is not None and last22['name']=='aten::copy_':
                    break
                j+=1
            flushes.append(dict(idx=i,rs=x,rec=recs[j],last=last22,recidx=j))
    return recs,pushes,flushes
if __name__=='__main__':
    acts,rem=queue_sim()
    nf=sum((a[0] is not None)+(a[2] is not None) for a in acts)
    print('flushes per step (sim)',nf,'remaining',rem)
    for r in range(4):
        recs,p,f=parse(r)
        print(r,len(p),len(f))
