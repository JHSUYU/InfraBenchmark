import sys
from alloc import Alloc
from parse import parse, owned_in_bucket, BK
from buckets import numel
from layout import owners
def run(r, seg_order='increasing', verbose=False):
    M=parse(r)
    A=Alloc(seg_order)
    prev=None
    events=[]  # per accumulate: dict
    for m in range(18):
        if m%3==0 and m!=0: continue
        for b,f in enumerate(M[m]['flushes']):
            own=owned_in_bucket(r,b)
            assert len(own)==len(f['accs'])
            for p,acc in zip(own,f['accs']):
                nb=numel[p]*4
                blk=A.malloc(nb)
                lo=hi=None
                for (rr,s,e) in owners(p):
                    if rr==r: lo,hi=s,e
                ev={'m':m,'p':p,'ptr':blk.ptr,'nbytes':nb,'part':(blk.ptr+4*lo,blk.ptr+4*hi),'copy':acc['copy'],'add':acc['add'],'seg':blk.seg}
                events.append(ev)
                if prev is not None: A.free(prev)
                prev=blk
    return events,A
def classify(events, r):
    res={}
    for i,k in enumerate(events):
        st='correct'; why=[]
        for j in events[i+1:]:
            if j['m']!=k['m']: break
            a0,a1=k['part']; b0,b1=j['ptr'],j['ptr']+j['nbytes']
            if max(a0,b0)>=min(a1,b1): continue
            c=j['copy']; ad=k['add']
            if c['t_end_us']<ad['t_start_us']: s='wrong'
            elif c['t_start_us']>ad['t_end_us']: s='safe'
            else: s='unknown'
            why.append((j['p'],s,c['t_start_us'],c['t_end_us'],ad['t_start_us'],ad['t_end_us'],(max(a0,b0)-a0)//4,(min(a1,b1)-a0)//4))
            if s=='wrong': st='wrong'
            elif s=='unknown' and st=='correct': st='unknown'
        res[(k['m'],k['p'])]=(st,why)
    return res
if __name__=='__main__':
    for r in range(4):
        ev,A=run(r)
        print('rank',r,'ties',len(A.ties), A.ties[:3])
        res=classify(ev,r)
        for (m,p),(st,why) in res.items():
            if why:
                print(f"  m{m:2d} step{m//3} mb{m%3} {p:32s} {st:8s}", [(w[0],w[1],w[6],w[7]) for w in why])
