import pickle, random, sys
allev=pickle.load(open('events.pkl','rb'))
wres=pickle.load(open('weights.pkl','rb'))
def simulate(r, init_free, init_buf, policy='min'):
    ev=allev[r]
    free=set(init_free); counter=[max(list(init_free)+[init_buf])+1]
    pending=[]  # (done_time, addr)
    buf=init_buf
    slotX={}   # key -> addr
    slotY={}
    owner={}   # addr -> (role,key)
    fate={}    # key -> (taker, op) first allocation that took X's slot after its free
    watch={}   # addr -> key of freed X waiting for fate
    pendingY=None
    def alloc(t, role, key, op):
        for p in list(pending):
            if p[0]<=t: pending.remove(p); free.add(p[1])
        if free:
            a=min(free); free.remove(a)
        else:
            a=counter[0]; counter[0]+=1
        if a in watch:
            k=watch.pop(a); fate[k]=(role,key,op)
        return a
    last_push_key=None
    for e in ev:
        if e['kind']=='allocY':
            slotY[e['key']]=alloc(e['t'],'Y',e['key'],e['op'])
        elif e['kind']=='allocX':
            slotX[e['key']]=alloc(e['t'],'X',e['key'],e['op'])
        elif e['kind']=='pushX':
            a=slotX[e['key']]; free.add(a); watch[a]=e['key']; last_push_key=e['key']
        elif e['kind']=='flush':
            if e['used']:
                old=buf; buf=alloc(e['t'],'buf',None,e)
                pending.append((e['done'],old))
            if last_push_key is not None:
                # Y of the pushed weight is freed after its hook (after this flush)
                free.add(slotY[last_push_key]); last_push_key=None
    return fate
def classify(r,key,fate):
    s,b,which=key
    v=wres[(r,s,b)]
    push=v['fc2w_push'] if which=='fc2' else v['fc1w_push']
    if key not in fate: return 'never-reused'
    role,k2,op=fate[key]
    if role=='buf': return 'buf(safe)'
    if op['t_start_us']>push['t_end_us']: return f'{role}{k2[2]}{k2[1]} after(ok)'
    if op['t_end_us']<push['t_start_us']: return f'{role}{k2[2]}{k2[1]} BEFORE(wrong)'
    return f'{role}{k2[2]}{k2[1]} OVERLAP(unknown)'
if __name__=='__main__':
    qs=[(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1')]
    qs+= [(r,2,2,'fc1') for r in range(4)]+[(r,5,5,'fc1') for r in range(4)]+[(r,0,3,'fc1') for r in range(4)]+[(r,1,5,'fc2') for r in range(4)]+[(r,7,2,'fc1') for r in range(4)]
    out={q:{} for q in qs}
    for trial in range(300):
        rnd=random.Random(trial)
        nf=rnd.randint(0,8)
        addrs=rnd.sample(range(40),nf+1)
        fates={r:simulate(r,set(addrs[1:]),addrs[0]) for r in range(4)}
        for q in qs:
            r,s,b,w=q
            c=classify(r,(s,b,w),fates[r])
            out[q][c]=out[q].get(c,0)+1
    for q in qs: print(q,out[q])
