import sys, json, random, collections
sys.path.insert(0,'.')
import run as R
from sim import Pool, Blk, SEG
from alloc_events import SZ_FC

def make_init(seed):
    rnd=random.Random(seed)
    def init_pool(variant):
        P=Pool(addr_dir=1)
        segs=[]
        # S1: persistent layout with optional free gaps
        P1=6262272
        lay=[('P1',P1),('P2',P1)]
        gap=rnd.choice([0,0,0,rnd.randrange(1,12)*512*256])
        if gap: lay.append((None,gap))
        lay.append(('B_init',SZ_FC))
        rest=SEG-sum(s for _,s in lay)
        lay.append(('P3',rest))
        segs.append(lay)
        mode=rnd.choice(['none','low','high','low2'])
        extra=[(None,SEG)]
        if mode=='low2':
            # a free segment with an allocated persistent small-ish block inside
            a=rnd.randrange(1,30)*512*512
            extra=[(None,a),('X',rnd.randrange(3,12)*1048576),(None,0)]
            extra[-1]=(None,SEG-a-extra[1][1])
        if mode in('low','low2'): segs.insert(0,extra)
        elif mode=='high': segs.append(extra)
        for seglayout in segs:
            seg=P.new_segment(sum(sz for _,sz in seglayout))
            blocks=[]; ptr=seg.ptr
            for nm,sz in seglayout:
                if sz<=0: continue
                b=Blk(ptr,sz,seg.seg); ptr+=sz
                if blocks: blocks[-1].next=b; b.prev=blocks[-1]
                blocks.append(b)
                if nm is None: P._ins(b)
                else: b.alloc=True; b.name=nm; P.byname[nm]=b
        return P, (gap,mode)
    return init_pool

Q=json.load(open('../app/questions.json'))
tab=collections.defaultdict(collections.Counter)
N=int(sys.argv[1]) if len(sys.argv)>1 else 40
cache={}
for seed in range(N):
    ip=make_init(seed)
    info=[None]
    def wrap(v):
        P,inf=ip(v); info[0]=inf; return P
    R.init_pool=wrap
    allres={}
    for r in range(4): allres.update(R.run(r,'x'))
    for e in Q['local_gradient']:
        if 'in_proj' in e['tensor']: continue
        tab[('LG',e['rank'],e['step'],e['tensor'])][allres[(e['rank'],e['step'],e['tensor'])][0]]+=1
    for e in Q['applied']:
        sts=[allres[(r,e['step'],e['tensor'])][0] for r in range(4)]
        v='wrong' if 'wrong' in sts else ('unknown' if 'unknown' in sts else 'correct')
        tab[('AP',e['step'],e['tensor'])][v]+=1
for k,v in tab.items(): print(k,dict(v))
