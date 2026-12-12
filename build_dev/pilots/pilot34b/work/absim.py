# Abstract simulation of exact-size (S) blocks on the compute stream with min-address policy.
import random, sys
def run(init_free, init_buf, K, nblocks=36, seed=0, verbose=False):
    free=set(init_free); nxt=[max(init_free|{init_buf})+1]
    pending=[]  # (release_flush_index, addr)
    flushno=[0]
    buf=[init_buf]
    log=[]
    def reclaim():
        for p in list(pending):
            if p[0]<=flushno[0]: pending.remove(p); free.add(p[1])
    def alloc():
        reclaim()
        if free:
            a=min(free); free.remove(a); return a
        a=nxt[0]; nxt[0]+=1; return a
    def flush(realloc=True):
        flushno[0]+=1   # sync/query: flushes up to flushno-K complete
        if realloc:
            old=buf[0]; buf[0]=alloc(); pending.append((flushno[0]+K, old))
    out=[]
    for b in range(nblocks):
        Y2=alloc(); X2=alloc()
        flush()           # F_a
        free.add(X2)      # push X2 (bug: immediately free)
        flush(); A_b=buf[0]   # F_b
        free.add(Y2)
        Y1=alloc(); X1=alloc()
        fc2_over = 'realloc' if A_b==X2 else ('Y1' if Y1==X2 else ('X1' if X1==X2 else 'later'))
        flush()          # F_c
        free.add(X1)
        flush(); A_d=buf[0]  # F_d
        free.add(Y1)
        fc1_over = 'realloc' if A_d==X1 else 'later'
        flush()  # F_e
        flush(realloc=False) # F_f
        out.append((fc2_over,fc1_over))
    return out
for K in (1,2,3,4):
    res={}
    for trial in range(200):
        rnd=random.Random(trial)
        n=rnd.randint(0,6)
        addrs=rnd.sample(range(20),n+1)
        o=run(set(addrs[1:]),addrs[0],K)
        tail=tuple(o[-6:])
        res[tail]=res.get(tail,0)+1
    print('K',K)
    for t,c in sorted(res.items(),key=lambda x:-x[1])[:5]: print('  ',c,t[:3])
