import sys, random; sys.path.insert(0,'.')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import sim, events
from sim import *
with contextlib.redirect_stdout(io.StringIO()):
    from sens import Q, AP
from collections import Counter
MB=1048576; S=1146880
def layout(seed):
    rnd=random.Random(seed)
    def f(A):
        nseg=rnd.randint(1,4)
        addrs=rnd.sample(range(0,40),nseg)
        persist=[6262080]*rnd.randint(2,4)+[S]  # last one is B0init
        tags=[]
        for k,ad in enumerate(addrs):
            seg=A.add_segment(ad*25*MB,20*MB)
            a=ad*25*MB; end=a+20*MB
            items=[]
            while True:
                if persist and rnd.random()<0.6:
                    sz=persist.pop(rnd.randrange(len(persist))); tag='B0init' if sz==S and 'B0init' not in A.bytag else f'p{len(tags)}'
                else:
                    sz=rnd.choice([S,S,S,1228800,1310720,409600*3,2*MB,3*MB]); tag=f'g{len(tags)}'
                if a+sz>end: 
                    if tag.startswith('p') or tag=='B0init': persist.append(sz)
                    break
                A.place(seg,a,sz,tag); tags.append(tag); a+=sz
                if rnd.random()<0.15: break
        # leftover persistents into a new segment
        if persist:
            seg=A.add_segment(45*25*MB,40*MB); a=45*25*MB
            for sz in persist:
                tag='B0init' if sz==S and 'B0init' not in A.bytag else f'p{len(tags)}'
                A.place(seg,a,sz,tag); tags.append(tag); a+=sz
        for t in tags:
            if t.startswith('g') and rnd.random()<0.8: A.free(t,0)
        A.next_seg_addr=rnd.choice([0,10,30,50])*25*MB+1000*MB
    return f
N=int(sys.argv[1])
cntL=[Counter() for _ in Q]; cntA=[Counter() for _ in AP]; cntAr=[Counter() for _ in AP]
for seed in range(N):
    lf=layout(seed+1000)
    R={r:run(r,lf)[0] for r in range(4)}
    for i,(r,si,nm) in enumerate(Q): cntL[i][R[r][(si,nm)][0][0]]+=1
    for i,(si,nm) in enumerate(AP):
        cntA[i]['w' if any(R[r][(si,nm)][0][0]=='w' for r in range(4)) else ('u' if any(R[r][(si,nm)][0][0]=='u' for r in range(4)) else 'c')]+=1
        cntAr[i][''.join(R[r][(si,nm)][0][0] for r in range(4))]+=1
for i,q in enumerate(Q): print('LG',q,dict(cntL[i]))
for i,q in enumerate(AP): print('AP',q,dict(cntA[i]),dict(cntAr[i]))
