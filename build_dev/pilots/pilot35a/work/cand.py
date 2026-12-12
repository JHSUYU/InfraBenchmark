import sys,json; sys.path.insert(0,'.')
from parse import *
def rel(o,c):
    if o['t_end_us']<c['t_start_us']: return 'B'   # before read
    if o['t_start_us']>c['t_end_us']: return 'A'
    return 'O'
def analyze(r,L,m,fa,s):
    out=parse_backward(L,m[s],fa[s])
    res={}
    for tok,d,_ in out:
        if tok[0]!='qcopy' or numel(tok[1])!=286720: continue
        # s7 ops after the copy's submission (host order)
        later=[o for o in L[d['seq']+1:] if o['type']=='op' and o['stream']==7]
        # candidate large writers: mm with nt/TN kernels (grad weight), copy_ on s7, cat
        cands=[]
        for o in later[:80]:
            if o['t_start_us']>d['t_end_us']: break
            nm=o['name']; k=o['kernels'][0] if o['kernels'] else ''
            tag=None
            if nm=='aten::mm' and ('_nt' in k or 'TN' in k or 'nt' in k.split('_')[-1]): tag='mmW'
            elif nm=='aten::copy_': tag='copy'
            elif nm=='aten::cat': tag='cat'
            elif nm=='aten::embedding_dense_backward': tag='emb'
            elif nm=='aten::add': tag='add'
            if tag: cands.append((tag,o['seq'],rel(o,d)))
        res[tok[1]]=(d['seq'],d['t_start_us'],d['t_end_us'],cands)
    return res
if __name__=='__main__':
    r=int(sys.argv[1]); s=int(sys.argv[2])
    L=load(r); m,fa=step_regions(L)
    res=analyze(r,L,m,fa,s)
    for p in ORDER:
        if p in res:
            print(p,res[p][0],res[p][1:3],' '.join(f'{a}{b%100000}{c}' for a,b,c in res[p][3]))
