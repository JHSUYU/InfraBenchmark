import json,sys
from collections import defaultdict,deque
from model import *
from parse import build
BN='ABCDEFGHIJ'
class Rank:
    def __init__(self,rank):
        self.rank=rank
        self.recs,self.steps=build(rank)
        self._graph()
        self._ops()
    def _graph(self):
        recs=self.recs
        succ=defaultdict(list)
        last_on_stream={}
        last_record={}
        for r in recs:
            s=r.get('stream')
            q=r['seq']
            if r['type'] in ('op','event_record','event_wait'):
                if s in last_on_stream: succ[last_on_stream[s]].append(q)
                last_on_stream[s]=q
            if r['type']=='event_record': last_record[r['event']]=q
            if r['type']=='event_wait' and r['event'] in last_record:
                succ[last_record[r['event']]].append(q)
        # host syncs: sync_device -> all previously issued stream items precede all later issued items
        # implement with a virtual node per sync
        self.succ=succ
        # add sync nodes
        n=len(recs)
        for r in recs:
            if r['type']=='sync_device':
                v=('sync',r['seq'])
                for s,q in list(self._last_before(r['seq']).items()):
                    succ[q].append(v)
                nxt=self._first_after(r['seq'])
                for q in nxt.values(): succ[v].append(q)
            if r['type']=='sync_stream':
                v=('sync',r['seq'])
                lb=self._last_before(r['seq'])
                if r['stream'] in lb: succ[lb[r['stream']]].append(v)
                for q in self._first_after(r['seq']).values(): succ[v].append(q)
    def _last_before(self,seq):
        d={}
        for r in self.recs[:seq]:
            if r['type'] in ('op','event_record','event_wait'): d[r['stream']]=r['seq']
        return d
    def _first_after(self,seq):
        d={}
        for r in self.recs[seq+1:]:
            if r['type'] in ('op','event_record','event_wait') and r['stream'] not in d: d[r['stream']]=r['seq']
        return d
    def reach(self,a,b):
        if a==b: return True
        seen={a}; dq=deque([a])
        while dq:
            x=dq.popleft()
            for y in self.succ.get(x,()):
                if y==b: return True
                if isinstance(y,int) and isinstance(b,int) and y>b: continue
                if y not in seen: seen.add(y); dq.append(y)
        return False
    def rel(self,a,b):
        """relation of op a to op b: 'before','after','overlap' (+forced flag)"""
        A=self.recs[a]; B=self.recs[b]
        if a<b and self.reach(a,b): return 'before','forced'
        if b<a and self.reach(b,a): return 'after','forced'
        if A['t_end_us']<B['t_start_us']: return 'before','time'
        if B['t_end_us']<A['t_start_us']: return 'after','time'
        return 'overlap','time'
    def _ops(self):
        # per step: list of buffer ops
        self.bops={}
        for st,info in self.steps.items():
            if not info['complete']: continue
            ops=[]
            copies=info['copies']
            names=[p for p in order if p!='tok.weight']
            assert len(copies)==len(names),(len(copies),len(names))
            pidx={}
            for c,p in zip(copies,names): pidx[p]=c['seq']
            bk_info=[]
            for k,bk in enumerate(buckets):
                lay,nk=layout(bk)
                f=info['flushes'][k]
                o20=f['ops20']; o16=f['ops16']
                sp=spans(bk)
                hascat= len(sp)>1
                d={'k':k,'n':nk,'lay':lay,'spans':sp,'cat':hascat}
                assert o20[0]['name']=='aten::div_'
                d['DIV']=o20[0]['seq']
                rest=o20[1:]
                if hascat:
                    assert rest[0]['name']=='aten::cat'; d['CAT']=rest[0]['seq']; rest=rest[1:]
                d['AR']=o16[0]['seq']
                d['READ']=d['CAT'] if hascat else d['AR']
                rest=[x for x in rest if x['name']=='aten::copy_']
                myspans=[s for s in sp if s[0]==self.rank] if hascat else []
                d['CB']=[]
                for s,x in zip(myspans,rest[:len(myspans)]):
                    d['CB'].append(((s[1],s[1]+s[2]),x['seq']))
                rest=rest[len(myspans):]
                own=owned_params(bk,self.rank) if k<9 else (['tok.weight'] if self.rank==0 else [])
                assert len(own)==len(rest),(self.rank,st,k,own,len(rest))
                d['K']={p:x['seq'] for p,x in zip(own,rest)}
                d['W']={p:pidx[p] for p in bk if p in pidx}
                bk_info.append(d)
            self.bops[st]=bk_info
R=[Rank(r) for r in range(4)]
def where(t):
    for k,bk in enumerate(buckets):
        if t in bk: return k
def subranges(lo,hi,cuts):
    pts=sorted(set([lo,hi]+[c for c in cuts if lo<c<hi]))
    return list(zip(pts[:-1],pts[1:]))
def handed(rank,step,t,verbose=True):
    rk=R[rank]; B=rk.bops[step]; k=where(t); d=B[k]
    lo,hi=d['lay'][t]; wT=d['W'][t]
    # foreign writes
    fw=[]
    if k>0:
        p=B[k-1]
        fw.append(('prev-DIV',(0,p['n']),p['DIV'],'prev'))
        if not p['cat']: fw.append(('prev-AR',(0,p['n']),p['AR'],'prev'))
        for (rg,s) in p['CB']: fw.append(('prev-CB',rg,s,'prev'))
    if k<8:
        nx=B[k+1]
        for q,s in nx['W'].items(): fw.append(('next-W:'+q,nx['lay'][q],s,'next'))
    cuts=[]
    for f in fw: cuts+=list(f[1])
    res=[]
    for a,b in subranges(lo,hi,cuts):
        st='intact'; why=[]
        for name,(x,y),s,kind in fw:
            if not (x<=a and b<=y): 
                assert b<=x or a>=y
                continue
            if kind=='prev':
                r,how=rk.rel(s,wT)  # relation of foreign op to W_T
                if r=='after': st2='corrupted'
                elif r=='before': st2='intact'
                else: st2='unknown'
            else:
                r,how=rk.rel(s,d['READ'])
                if r=='before': st2='corrupted'
                elif r=='after': st2='intact'
                else: st2='unknown'
            why.append((name,r,how,st2))
            if st2=='corrupted': st='corrupted'
            elif st2=='unknown' and st!='corrupted': st='unknown'
        res.append(((a,b),st,why))
    return res
def summarize(res):
    sts=[s for _,s,_ in res]
    if 'corrupted' in sts: return 'corrupted'
    if 'unknown' in sts: return 'unknown'
    return 'intact'
def applied(step,t,verbose=True):
    k=where(t)
    own=[p for p,_,_ in owners(t)]
    per_rank={r:handed(r,step,t) for r in range(4)}
    lo,hi=layout(buckets[k])[0][t]
    out=[]
    # element-level combination: build cuts
    cuts=[]
    for r in range(4):
        for (a,b),_,_ in per_rank[r]: cuts+=[a,b]
    # owner keep-read check
    okinfo=[]
    for o in own:
        rk=R[o]; d=rk.bops[step][k]
        Kt=d['K'][t]
        nx=rk.bops[step][k+1] if k<8 else None
        if nx:
            for q,s in nx['W'].items():
                x,y=nx['lay'][q]
                if max(x,lo)<min(y,hi):
                    cuts+=[x,y]
    for a,b in subranges(lo,hi,cuts):
        st='correct'; why=[]
        for r in range(4):
            for (x,y),s,w in per_rank[r]:
                if x<=a and b<=y:
                    if s=='corrupted': st='wrong'; why.append(('handed',r,s))
                    elif s=='unknown' and st!='wrong': st='unknown'; why.append(('handed',r,s))
        for o in own:
            # does o own this element? (element offsets relative to tensor)
            rk=R[o]; d=rk.bops[step][k]; Kt=d['K'][t]
            ea,eb=a-lo,b-lo
            if not any(p==o and pa<=ea and eb<=pb for p,pa,pb in owners(t)): continue
            if d['cat']:
                RWs=[s for (rg,s) in d['CB'] if rg[0]<=a and b<=rg[1]]
                assert len(RWs)==1; RW=RWs[0]
            else: RW=d['AR']
            nx=rk.bops[step][k+1] if k<8 else None
            if nx:
                for q,s in nx['W'].items():
                    x,y=nx['lay'][q]
                    if x<=a and b<=y:
                        r1,h1=rk.rel(RW,s); r2,h2=rk.rel(s,Kt)
                        if r1=='before' and r2=='before': s2='wrong'
                        elif r1=='after' or r2=='after': s2='correct'
                        else: s2='unknown'
                        why.append(('keep',o,q,r1,h1,r2,h2,s2))
                        if s2=='wrong': st='wrong'
                        elif s2=='unknown' and st!='wrong': st='unknown'
        out.append(((a,b),st,why))
    return out
def explain(rank,step,t):
    rk=R[rank]; B=rk.bops[step]; k=where(t); d=B[k]
    def P(seq):
        r=rk.recs[seq]; return '%s@%d s%d [%.1f,%.1f]'%(r['name'].split('::')[1],seq,r['stream'],r['t_start_us'],r['t_end_us'])
    print('rank',rank,'step',step,t,'bucket',BN[k],'W_T',P(d['W'][t]),'DIV',P(d['DIV']),'READ',P(d['READ']))
    for x in handed(rank,step,t):
        print('   ',x)
