import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32b/work')
from names import push_names
C=286720
def numel(name):
    if name=='out_bias': return 1024
    if name in ('ln_f.weight','ln_f.bias'): return 320
    if name=='pos': return 10240
    if name=='tok.weight': return 327680
    s=name.split('.',2)[2]
    return {'fc2.weight':286720,'fc2.bias':320,'fc1.weight':286720,'fc1.bias':896,'ln2.weight':320,'ln2.bias':320,
            'attn.in_proj_weight':307200,'attn.in_proj_bias':960,'attn.out_proj.weight':102400,'attn.out_proj.bias':320,
            'sink':320,'ln1.weight':320,'ln1.bias':320}[s]
def simulate():
    """returns list of actions: ('push',n,packed) ('flush',params,realloc,kind)"""
    q=[]; acts=[]
    def flush(kind):
        if not q: return
        used=any(numel(p)<=C for p in q)
        acts.append(('flush',list(q),used,kind))
        q.clear()
    for n,p in enumerate(push_names()):
        if sum(numel(x) for x in q)+numel(p)>C and q: flush('pre')
        packed = sum(numel(x) for x in q)+numel(p)<=C
        acts.append(('push',n,p,packed))
        q.append(p)
        if sum(numel(x) for x in q)>=C: flush('post')
    flush('final')
    return acts
if __name__=='__main__':
    a=simulate()
    print(sum(1 for x in a if x[0]=='flush'))
    for x in a[:40]: print(x)
