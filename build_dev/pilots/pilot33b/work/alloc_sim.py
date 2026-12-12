import sys, bisect
from parse import *
from flushes import ACTS, FL, trace_flushes, numel
X=1146880; INP=1228800; TOK=1310720; OPTSZ=6262272
SEG=20971520; KSMALL=1048576

def build_events(rank):
    R,P,S=parse(rank)
    F=trace_flushes(R)
    ops7=[r for r in R if r['type']=='op' and r['stream']==7]
    seqs7=[o['seq'] for o in ops7]
    ev=[]  # (t, order, kind, args)
    order=[0]
    def add(t,kind,*args):
        order[0]+=1; ev.append((t,order[0],kind,args))
    # map flush index -> trace flush
    for s in range(8):
        ps=[p for p in P if p['step']==s]
        # step boundary seqs
        start_seq = R[S[s]]['seq']
        end_seq = R[S[s+1]]['seq'] if s+1<len(S) else 10**9
        st7=[o for o in ops7 if start_seq<=o['seq']<end_seq]
        # T1
        nb=[i for i,o in enumerate(st7) if o['name']=='aten::nll_loss_backward'][0]
        mms=[o for o in st7[nb:nb+6] if o['name']=='aten::mm']
        T1=mms[1]
        add(T1['t_submit_us'],'alloc',f's{s}.T1',TOK,T1)
        fi=0  # flush index within step
        flush_iter=iter(range(38))
        for i,a in enumerate(ACTS):
            name=NAMES[i]; p=ps[i]
            # producer allocations before the push
            if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
                j=bisect.bisect_left(seqs7,p['rec']['seq'])-1
                W=ops7[j-1]
                add(W['t_submit_us'],'alloc',f's{s}.{name}',X,W)
            if name.endswith('in_proj_weight'):
                j=bisect.bisect_left(seqs7,p['rec']['seq'])
                cat=[o for o in ops7[:j] if o['name']=='aten::cat' and o['seq']>start_seq][-1]
                add(cat['t_submit_us'],'alloc',f's{s}.{name}',INP,cat)
            if name=='tok.weight':
                E=[o for o in st7 if o['name']=='aten::embedding_dense_backward'][0]
                k=st7.index(E); T2=st7[k+1]; assert T2['name']=='aten::add'
                add(E['t_submit_us'],'alloc',f's{s}.E',TOK,E)
                add(T2['t_submit_us'],'alloc',f's{s}.tok.weight',TOK,T2)
                add(T2['t_submit_us']+0.01,'free',f's{s}.T1')
                add(T2['t_submit_us']+0.02,'free',f's{s}.E')
            last_t=None
            for x in a:
                if x[0]=='flush':
                    k=next(flush_iter)
                    tf=F[s*38+k]
                    t=tf['end_rec']['t_us']; last_t=t
                    names=x[1]
                    used=any(numel(n)<=286720 for n in names)
                    if used:
                        add(t,'realloc',tf['done'])
                    else:
                        # unpacked single param: defer its grad block
                        assert len(names)==1
                        add(t,'defer',f's{s}.{names[0]}',tf['done'])
            if name.endswith('fc2.weight') or name.endswith('fc1.weight'):
                add(last_t+0.05,'free',f's{s}.{name}')
        # optimizer flatten
        cats=[o for o in st7 if o['name']=='aten::cat']
        fe=[o for o in st7 if o['name']=='aten::_foreach_add_'][0]
        oc=[o for o in cats if o['seq']<fe['seq']][-1]
        add(oc['t_submit_us'],'alloc',f's{s}.OPT',OPTSZ,oc)
        cp=[o for o in st7 if o['name']=='aten::copy_' and o['seq']>fe['seq']][0]
        add(cp['t_submit_us']+0.05,'free',f's{s}.OPT')
    ev.sort()
    return R,P,ev

class Alloc:
    def __init__(self, init_layout):
        self.segs=[]  # each: list of [addr,size,state,name]  state: 'free','alloc','pend'
        self.next_base=0
        self.pending=[]  # (completion, name)
        self.where={}
        for seg in init_layout:
            base=self.next_base; self.next_base+=seg['size']+ (1<<30)
            blocks=[]; a=base
            for (nm,sz) in seg['blocks']:
                blocks.append([a,sz,'alloc' if nm else 'free',nm]); 
                if nm: self.where[nm]=a
                a+=sz
            if a<base+seg['size']: blocks.append([a,base+seg['size']-a,'free',None])
            self.segs.append(blocks)
    def process(self,t):
        keep=[]
        for (c,nm) in sorted(self.pending):
            if c<=t: self._free(nm)
            else: keep.append((c,nm))
        self.pending=keep
    def _find(self,nm):
        for si,seg in enumerate(self.segs):
            for bi,b in enumerate(seg):
                if b[3]==nm and b[2]!='free': return si,bi
        raise KeyError(nm)
    def _free(self,nm):
        si,bi=self._find(nm); seg=self.segs[si]
        seg[bi][2]='free'; seg[bi][3]=None
        # merge
        if bi+1<len(seg) and seg[bi+1][2]=='free':
            seg[bi][1]+=seg[bi+1][1]; del seg[bi+1]
        if bi>0 and seg[bi-1][2]=='free':
            seg[bi-1][1]+=seg[bi][1]; del seg[bi]
    def malloc(self,nm,size,t):
        self.process(t)
        best=None
        for si,seg in enumerate(self.segs):
            for bi,b in enumerate(seg):
                if b[2]=='free' and b[1]>=size:
                    key=(b[1],b[0])
                    if best is None or key<best[0]: best=(key,si,bi)
        if best is None:
            base=self.next_base; self.next_base+=SEG+(1<<30)
            self.segs.append([[base,SEG,'free',None]])
            si=len(self.segs)-1; bi=0
        else:
            _,si,bi=best
        seg=self.segs[si]; b=seg[bi]
        rem=b[1]-size
        if rem>KSMALL:
            seg.insert(bi+1,[b[0]+size,rem,'free',None]); b[1]=size
        b[2]='alloc'; b[3]=nm
        return (b[0],b[1])
    def defer(self,nm,completion):
        si,bi=self._find(nm); self.segs[si][bi][2]='pend'
        self.pending.append((completion,nm))
    def free(self,nm,t):
        self._free(nm)

def run(rank, init_layout, verbose=False):
    R,P,ev=build_events(rank)
    A=Alloc(init_layout)
    curF='F0'; fcount=[0]
    history=[]
    live={'F0':(A.where['F0'],X,None,0.0)}
    for (t,o,kind,args) in ev:
        if kind=='alloc':
            nm,size,op=args
            a=A.malloc(nm,size,t)
            live[nm]=(a[0],a[1],op,t)
        elif kind=='free':
            nm=args[0]
            a0,sz,op,t0=live.pop(nm); A.free(nm,t)
            history.append((nm,a0,sz,t0,op,t,'imm'))
        elif kind=='defer':
            nm,c=args
            a0,sz,op,t0=live.pop(nm); A.defer(nm,c)
            history.append((nm,a0,sz,t0,op,t,'def'))
        elif kind=='realloc':
            c=args[0]
            fcount[0]+=1; newF=f'F{fcount[0]}'
            a=A.malloc(newF,X,t)
            live[newF]=(a[0],a[1],None,t)
            a0,sz,op,t0=live.pop(curF); A.defer(curF,c)
            history.append((curF,a0,sz,t0,op,t,'def'))
            curF=newF
    # all allocations with ops (writers) for overlap checks
    allocs=[]
    for h in history: allocs.append(h)
    for nm,(a0,sz,op,t0) in live.items(): allocs.append((nm,a0,sz,t0,op,1e18,'live'))
    return R,P,allocs

def analyze(rank, init_layout):
    R,P,allocs=run(rank, init_layout)
    res={}
    byname={h[0]:h for h in allocs}
    for s in range(8):
        ps=[p for p in P if p['step']==s]
        for i,n in enumerate(NAMES):
            if not (n.endswith('fc2.weight') or n.endswith('fc1.weight')): continue
            nm=f's{s}.{n}'
            h=byname[nm]; a0,sz,tfree=h[1],h[2],h[5]
            C=ps[i]['copy']
            # writers: allocations with op, alloc time after tfree, overlapping [a0,a0+X)
            verdict='correct'; details=[]
            for g in allocs:
                if g[4] is None: continue
                if g[3]<=tfree: continue
                if g[1]<a0+X and a0<g[1]+g[2]:
                    op=g[4]
                    if op['t_start_us']>=C['t_end_us']: continue
                    if op['t_end_us']<=C['t_start_us']:
                        verdict='wrong'; details.append(g[0])
                    else:
                        if verdict!='wrong': verdict='unknown'
                        details.append(g[0]+'?')
            res[(s,n)]=(verdict,details)
    return res
