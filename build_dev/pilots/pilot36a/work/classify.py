import sys,json; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *; from fcmap import fcinfo
def rel(c,w):
    if hb(c,w) or c['t_end_us']<=w['t_start_us']: return 'C'   # copy before write
    if w['t_end_us']<=c['t_start_us']: return 'W'  # write before copy
    return '?'
def run(r):
    out,recs,ops=fcinfo(r)
    fcs=[e for e in out if ('fc1.weight' in e['name'] or 'fc2.weight' in e['name'])]
    res={}
    for i,e in enumerate(fcs):
        c=e['copy']
        # subsequent fc pushes' producers (M = prev[-3] mm, G = prev[-1] copy_)
        nxt=[f for f in fcs[i+1:i+3]]
        s=[]
        for f in nxt:
            M=f['prev'][-3]; G=f['prev'][-1]
            assert M['name']=='aten::mm' and G['name']=='aten::copy_', (M['name'],G['name'])
            s.append(f"{f['name'].split('.',2)[1]}.{f['name'].split('.')[2]}:M{rel(c,M)}G{rel(c,G)}")
        res[(e['step'],e['name'])]=s
    return res
if __name__=='__main__':
    for r in range(4):
        res=run(r)
        print('rank',r)
        for k,v in res.items(): print('  ',k,v)
