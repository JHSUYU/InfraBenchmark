import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_2/work')
import actions, alloc_sim
from alloc_sim import *
orig_extract = actions.extract
def rtime(r):
    return r.get('t_us', r.get('t_submit_us'))
def annotate(rank):
    recs, acts = orig_extract(rank)
    idx_by_t = {}
    for i, r in enumerate(recs):
        if r['type']=='event_record' and r['stream']==22:
            idx_by_t[r['t_us']] = i
    for a in acts:
        if a['kind']!='malloc': continue
        if 'op' in a:
            i=a['op']; a['tlo']=rtime(recs[i-1]); a['thi']=recs[i]['t_submit_us']
        elif a.get('info')=='buf_0':
            a['tlo']=a['t']-1; 
            # next record after
            a['thi']=a['t']+1  # mean op +1 ; approximate
        else:
            ri = idx_by_t[a['t']-0.5]
            a['tlo']=recs[ri]['t_us']; a['thi']=rtime(recs[ri+1])
    return recs, acts
def mk(which):
    def ex(rank):
        recs, acts = annotate(rank)
        acts=[dict(a) for a in acts]
        for a in acts:
            if a['kind']=='malloc':
                # keep ordering: shift only the time used for process_events
                a['pt'] = a[which]
        return recs, acts
    return ex
# patch Alloc.malloc to use pt via a wrapper around run: easier to monkeypatch process time
orig_malloc = alloc_sim.Alloc.malloc
res={}
for which in ['t','tlo','thi']:
    def ex(rank, which=which):
        recs, acts = annotate(rank)
        acts=[dict(a) for a in acts]
        for a in acts:
            if a['kind']=='malloc':
                a['pt']=a[which] if which!='t' else a['t']
        return recs, acts
    alloc_sim.extract = ex
    # monkeypatch: run() calls A.malloc(size, tag, x['t']); replace with pt by temporarily editing acts t? keep order: use stable trick
    def run_pt(rank, init=None):
        recs, acts = ex(rank)
        A = alloc_sim.Alloc(init if init is not None else default_init())
        watches=[]
        for x in acts:
            k=x['kind']
            if k=='malloc':
                b=A.malloc(x['size'],x['tag'],x['pt'])
                lo,hi=b.addr,b.addr+b.size
                for w in watches:
                    if w['closed']: continue
                    if x['t']>recs[w['copy']]['t_end_us']:
                        w['closed']=True; continue
                    newun=[]
                    for (a1,a2) in w['unclaimed']:
                        o1,o2=max(a1,lo),min(a2,hi)
                        if o1<o2:
                            w['claims'].append((x['tag'],x.get('op'),o2-o1))
                            if a1<o1: newun.append((a1,o1))
                            if o2<a2: newun.append((o2,a2))
                        else: newun.append((a1,a2))
                    w['unclaimed']=newun
                    if not newun: w['closed']=True
            elif k=='free':
                b=A.find(x['tag']); lo,hi=b.addr,b.addr+b.size
                A.free(x['tag'],x['t'])
                if 'copy' in x:
                    watches.append(dict(param=x['param'],step=x['step'],copy=x['copy'],claims=[],unclaimed=[(lo,hi)],closed=False))
            else:
                A.dfree(x['tag'],x['t'],x['done'])
        out=[]
        for w in watches:
            c=recs[w['copy']]; v='correct'
            for tag,op,nb in w['claims']:
                if op is None: continue
                o=recs[op]
                if o['t_end_us']<c['t_start_us']: v='wrong'
                elif o['t_start_us']<=c['t_end_us'] and v!='wrong': v='unknown'
            out.append((w['step'],w['param'],v))
        return out
    for rank in range(4):
        for st,p,v in run_pt(rank):
            res.setdefault((rank,st,p),{})[which]=v
d={w:sum(1 for k in res if res[k][w]!=res[k]['t']) for w in ['tlo','thi']}
print('diffs',d)
for k in sorted(res):
    if len(set(res[k].values()))>1: print(k,res[k])
