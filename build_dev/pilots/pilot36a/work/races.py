import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *; from push import pushes; from names import push_names
NAMES=push_names()
def analyze(r, filt=None, out=sys.stdout):
    recs=load(r); ops=build(recs)
    ps=pushes(recs)
    s7=[o for o in ops if o['stream']==7]
    seq2op={o['seq']:o for o in ops}
    res=[]
    for n,(i,c) in enumerate(ps):
        step=n//82; name=NAMES[n%82]
        if filt and not filt(name): continue
        # first s7 op issued after the push copy
        later=[o for o in s7 if o['seq']>c['seq']]
        unordered=[o for o in later if not hb(c,o)]
        early=[o for o in unordered if o['t_start_us']<c['t_end_us']]
        res.append(dict(step=step,name=name,copy=c,later=later,unordered=unordered,early=early))
    return res,recs,ops
