import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse import load
def steps_s7(r):
    recs=load(r)
    # split into steps at nll_loss_backward; backward from nll_loss_backward to the _foreach_add_
    out=[];cur=None
    for d in recs:
        if d['type']!='op' or d['stream']!=7: continue
        if d['name']=='aten::nll_loss_backward':
            cur=[];out.append(cur)
        if cur is not None:
            cur.append(d)
        if d['name']=='aten::_foreach_add_':
            cur=None
    return recs,out
if __name__=='__main__':
    sigs={}
    for r in range(4):
        recs,st=steps_s7(r)
        for s,ops in enumerate(st):
            sig=tuple(d['name'] for d in ops)
            sigs.setdefault(sig,[]).append((r,s))
    print(len(sigs))
    for k,v in sigs.items(): print(len(k), v)
    recs,st=steps_s7(0)
    for i,d in enumerate(st[1]):
        print(i, d['seq'], d['name'], d['kernels'][:2])
