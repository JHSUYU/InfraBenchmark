import sys, random; sys.path.insert(0,'.')
import alloc
from sim import *
from sens import Q, AP
MB=1048576
S=1146880
def rand_layout(seed):
    rnd=random.Random(seed)
    def f(A):
        # randomize the address of newly created segments
        orig_malloc=A.malloc
        base=rnd.choice([0, 200*MB])
        seg1=A.add_segment(base,20*MB)
        items=[('p1',6262080),('p2',6262080),('B0init',S)]
        if rnd.random()<0.5: items.append(('p3',6262080))
        nfr=rnd.randint(0,3)
        for i in range(nfr): items.append((f'freegap{i}',rnd.choice([S,S,1228800,1310720,2*MB,rnd.randint(1,4)*MB])))
        rnd.shuffle(items)
        a=base; gaps=[]
        for tag,sz in items:
            if a+sz>base+20*MB: 
                if tag=='B0init':
                    seg=A.add_segment(base+300*MB,20*MB); A.place(seg,base+300*MB,S,'B0init')
                continue
            A.place(seg1,a,sz,tag)
            if tag.startswith('freegap'): gaps.append(tag)
            a+=sz
        for g in gaps: A.free(g,0)
        # new segment addresses: random
        A.next_seg_addr=rnd.choice([base+40*MB, max(0,base-100*MB)+1000*MB, 50*MB])
        # monkeypatch: random new segment address each time
        def add_segment_rand(addr,size,_orig=A.add_segment):
            return _orig(addr,size)
        return
    return f
N=int(sys.argv[1]) if len(sys.argv)>1 else 40
from collections import Counter
cntL=[Counter() for _ in Q]; cntA=[Counter() for _ in AP]
for seed in range(N):
    lf=rand_layout(seed)
    R={r:run(r,lf)[0] for r in range(4)}
    for i,(r,si,nm) in enumerate(Q): cntL[i][R[r][(si,nm)][0][0]]+=1
    for i,(si,nm) in enumerate(AP): cntA[i][''.join(R[r][(si,nm)][0][0] for r in range(4))]+=1
for i,q in enumerate(Q): print('LG',q,dict(cntL[i]))
for i,q in enumerate(AP): print('AP',q,dict(cntA[i]))
