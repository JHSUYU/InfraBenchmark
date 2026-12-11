# parameter layout and chunk structure
def params():
    P=[('pos',8192),('out_bias',4096),('tok.weight',4096*256)]
    for b in range(6):
        pre=f'blocks.{b}.'
        P+=[(pre+'ln1.weight',256),(pre+'ln1.bias',256),(pre+'attn.in_proj_weight',768*256),(pre+'attn.in_proj_bias',768),
            (pre+'attn.out_proj.weight',256*256),(pre+'attn.out_proj.bias',256),(pre+'ln2.weight',256),(pre+'ln2.bias',256),
            (pre+'fc1.weight',1024*256),(pre+'fc1.bias',1024),(pre+'fc2.weight',256*1024),(pre+'fc2.bias',256)]
    P+=[('ln_f.weight',256),('ln_f.bias',256)]
    return P
PL=params()
assert len(PL)==77
NUMEL=dict(PL)
START={}
c=0
for n,s in PL:
    START[n]=c; c+=s
TOTAL=c
assert TOTAL==5799936
W=4
PS=TOTAL//W
def owners(n):
    s=START[n]; e=s+NUMEL[n]
    return [p for p in range(W) if s< (p+1)*PS and e> p*PS]
def push_order(ln_order=('weight','bias')):
    o=['out_bias']+['ln_f.'+x for x in ln_order]
    for b in range(5,-1,-1):
        pre=f'blocks.{b}.'
        o+=[pre+'fc2.bias',pre+'fc2.weight',pre+'fc1.bias',pre+'fc1.weight']+[pre+'ln2.'+x for x in ln_order]
        o+=[pre+'attn.out_proj.bias',pre+'attn.out_proj.weight',pre+'attn.in_proj_bias',pre+'attn.in_proj_weight']+[pre+'ln1.'+x for x in ln_order]
    o+=['pos','tok.weight']
    assert sorted(o)==sorted(NUMEL)
    return o
CH=600000
def chunks(order):
    out=[];cur=[];num=0
    for n in order:
        if num+NUMEL[n]>CH and cur:
            out.append(cur);cur=[];num=0
        cur.append(n);num+=NUMEL[n]
    out.append(cur)
    return out
def spans(chunk):
    # returns list of (partition, chunk_offset, numel, [(param, param_off, n)])
    sp=[];cur=0;prev=-1
    for n in chunk:
        s=START[n]
        offs=[]
        for p in owners(n):
            off=max(0,p*PS-s)
            offs.append((p,off))
        offs.sort(key=lambda t:t[1])
        for i,(p,off) in enumerate(offs):
            num=(NUMEL[n]-off) if i==len(offs)-1 else offs[i+1][1]-off
            if p==prev:
                sp[-1][2]+=num; sp[-1][3].append((n,off,num))
            else:
                sp.append([p,cur,num,[(n,off,num)]])
            cur+=num; prev=p
    return sp
if __name__=='__main__':
    o=push_order()
    ch=chunks(o)
    for i,c in enumerate(ch):
        print('chunk',chr(65+i),len(c),sum(NUMEL[n] for n in c))
        off=0
        for n in c:
            print('   ',n,off,NUMEL[n],owners(n))
            off+=NUMEL[n]
        for s in spans(c): print('   SPAN P%d off=%d n=%d'%(s[0],s[1],s[2]), [(a,b,cc) for a,b,cc in s[3]])
        for r in range(4):
            sp=spans(c)
            nb=sum(1 for s in sp if s[0]==r) if len(sp)>1 else 0
            nk=sum(1 for n in c if r in owners(n)) if 'tok.weight' not in c or True else 0
            print('   rank',r,'B',nb,'K',nk,'total',nb+nk, 'cat' if len(sp)>1 else 'inplace')
