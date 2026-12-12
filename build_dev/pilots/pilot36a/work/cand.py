import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
import sim2
from hb import hb
from sim3 import LQ, AQ
def cands(r):
    recs,ev=sim2.build_events(r,'fwd')
    allocs=[(t,kw['tag'],kw['writer']) for (t,o,k,kw) in ev if k=='alloc' and kw.get('writer') is not None and kw['tag'][0]!='flat']
    frees=[(t,kw['tag'],kw['copy']) for (t,o,k,kw) in ev if k=='free' and 'copy' in kw]
    out={}
    for tf,tag,c in frees:
        lst=[]
        for ta,wt,w in allocs:
            if ta<=tf: continue
            if hb(c,w) or c['t_end_us']<=w['t_start_us']: continue
            rel='W' if (hb(w,c) or w['t_end_us']<=c['t_start_us']) else '?'
            lst.append((wt[0],wt[2] if len(wt)>2 else '',rel))
        out[(tag[1],tag[2])]=lst
    return out
if __name__=='__main__':
    C=[cands(r) for r in range(4)]
    for (r,s,n) in LQ:
        if 'in_proj' in n: continue
        print('L',r,s,n,C[r][(s,n)])
    for (s,n) in AQ:
        for r in range(4):
            print('A',s,n,'rank',r,C[r][(s,n)])
