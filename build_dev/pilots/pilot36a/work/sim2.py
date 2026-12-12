import sys, random
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import load, build, hb
from parse import parse, queue_sim, NAMES, numel, S
MB=1048576
def rnd(n): return ((n+511)//512)*512
SB=S*4
TOKB=327680*4
INB=307200*4

def prev_s7(recs, idx, names, k=1):
    out=[]; j=idx-1
    while j>=0 and len(out)<k:
        x=recs[j]
        if x['type']=='op' and x['stream']==7 and x['name'] in names: out.append(x)
        j-=1
    return out

def build_events(r, tokfull_free='fwd'):
    recs,pushes,flushes=parse(r)
    build(recs)
    acts,_=queue_sim()
    nsteps=len(pushes)//82
    ev=[]; cnt=[0]
    def add(t,kind,**kw):
        cnt[0]+=1; ev.append((t,cnt[0],kind,kw))
    nll=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::nll_loss_forward']
    fe=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::_foreach_add_']
    fi=0
    flatsz=rnd(sum((numel(n)+3)//4 for n in NAMES)*4)
    for s in range(nsteps):
        j=nll[s]
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::mean'): j+=1
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::mul'): j+=1
        tb=recs[j]['t_submit_us']-0.5
        add(tb,'alloc',size=SB,tag=('B',s,'buf0'),writer=None)
        add(tb+0.01,'freeB_old',prot=False)
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::_log_softmax_backward_data'): j+=1
        mms=[]
        while len(mms)<2:
            j+=1
            if recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::mm': mms.append(recs[j])
        wmm=[m for m in mms if m['kernels'][-1].endswith('nt') or 'nt' in m['kernels'][-1].split('_')[-1]]
        mt=mms[1]
        add(mt['t_submit_us'],'alloc',size=TOKB,tag=('Mtok',s),writer=mt)
        if s==0:
            k=nll[0]
            while not (recs[k]['type']=='event_record' and recs[k]['stream']==7 and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==14): k-=1
            cp=prev_s7(recs,k,['aten::copy_'])[0]
            add(cp['t_submit_us']-0.5,'alloc',size=TOKB,tag=('tokfull',0),writer=cp)
            if tokfull_free=='fwd':
                add(recs[nll[0]]['t_submit_us']+0.5,'free',tag=('tokfull',0))
            else:
                add(mt['t_submit_us']+0.5,'free',tag=('tokfull',0))
        for k in range(82):
            p=pushes[s*82+k]; name=NAMES[k]; fb,copied,fa=acts[k]
            pidx=p['idx']
            isfc = name.endswith('fc1.weight') or name.endswith('fc2.weight')
            if isfc:
                cp=prev_s7(recs,pidx,['aten::copy_'])[0]
                mm=prev_s7(recs,pidx,['aten::mm'],2)[1]
                add(mm['t_submit_us'],'alloc',size=SB,tag=('M',s,name),writer=mm)
                add(cp['t_submit_us'],'alloc',size=SB,tag=('G',s,name),writer=cp)
            if name.endswith('in_proj_weight'):
                wcat=prev_s7(recs,pidx,['aten::cat'],1)[0]
                add(wcat['t_submit_us'],'alloc',size=INB,tag=('Gin',s,name),writer=wcat)
            if name=='tok.weight':
                cp=prev_s7(recs,pidx,['aten::copy_'])[0]
                emb=prev_s7(recs,pidx,['aten::embedding_dense_backward'])[0]
                ad=prev_s7(recs,pidx,['aten::add'])[0]
                add(emb['t_submit_us'],'alloc',size=TOKB,tag=('emb',s),writer=emb)
                add(ad['t_submit_us'],'alloc',size=TOKB,tag=('addres',s),writer=ad)
                add(ad['t_submit_us']+0.1,'free',tag=('Mtok',s))
                add(ad['t_submit_us']+0.2,'free',tag=('emb',s))
                add(cp['t_submit_us'],'alloc',size=TOKB,tag=('Gtok',s),writer=cp)
            def do_flush(kind,params):
                nonlocal fi
                f=flushes[fi]; fi+=1
                if kind=='fb': assert f['recidx']<pidx
                else: assert f['idx']>pidx
                T=f['rec']['t_us']; av=f['last']['t_end_us']
                used=any(numel(x)<=S for x in params)
                big=[x for x in params if numel(x)>S]
                for x in big:
                    tg=('Gin',s,x) if 'in_proj' in x else ('Gtok',s)
                    add(T-0.02,'free',tag=tg,prot=True,avail=av)
                if used:
                    add(T,'alloc',size=SB,tag=('B',s,name,kind),writer=None)
                    add(T+0.01,'freeB_old',prot=True,avail=av)
                return f
            if fb is not None: do_flush('fb',fb)
            if copied and isfc:
                c=p['first22']; assert c['name']=='aten::copy_'
                add(c['t_submit_us']+0.05,'free',tag=('G',s,name),copy=c)
            if fa is not None: f=do_flush('fa',fa)
            if isfc:
                add(f['rec']['t_us']+0.05,'free',tag=('M',s,name))
            if name=='tok.weight':
                add(f['rec']['t_us']+0.05,'free',tag=('addres',s))
        stepcat=prev_s7(recs,fe[s],['aten::cat'])[0]
        add(stepcat['t_submit_us'],'alloc',size=flatsz,tag=('flat',s),writer=stepcat)
        add(recs[fe[s]]['t_submit_us']+0.5,'free',tag=('flat',s))
    ev.sort(key=lambda e:(e[0],e[1]))
    return recs,ev

class Alloc:
    def __init__(self):
        self.blocks=[]; self.nextseg=1<<40
    def newseg(self,segsz,addr=None):
        if addr is None:
            addr=self.nextseg; self.nextseg+=segsz+(1<<30)
        b=dict(addr=addr,size=segsz,state='free',avail=None,tag=None,seg=addr)
        self.blocks.append(b); self.blocks.sort(key=lambda b:b['addr']); return b
    def _merge(self,b):
        bl=self.blocks; i=bl.index(b)
        if i+1<len(bl):
            n=bl[i+1]
            if n['state']=='free' and n['seg']==b['seg'] and b['addr']+b['size']==n['addr']:
                b['size']+=n['size']; bl.pop(i+1)
        if i>0:
            p=bl[i-1]
            if p['state']=='free' and p['seg']==b['seg'] and p['addr']+p['size']==b['addr']:
                p['size']+=b['size']; bl.pop(i)
    def process(self,t):
        for b in [b for b in self.blocks if b['state']=='pending' and b['avail']<=t]:
            b['state']='free'; b['tag']=None; self._merge(b)
    def malloc(self,size,t,tag):
        self.process(t)
        c=[b for b in self.blocks if b['state']=='free' and b['size']>=size]
        if not c:
            segsz=20*MB if size<10*MB else ((size+2*MB-1)//(2*MB))*2*MB
            self.newseg(segsz)
            c=[b for b in self.blocks if b['state']=='free' and b['size']>=size]
        b=min(c,key=lambda b:(b['size'],b['addr']))
        rem=b['size']-size
        if rem>MB:
            nb=dict(addr=b['addr']+size,size=rem,state='free',avail=None,tag=None,seg=b['seg'])
            b['size']=size; self.blocks.append(nb); self.blocks.sort(key=lambda b:b['addr'])
        b['state']='alloc'; b['tag']=tag
        return b
    def free(self,b,prot=False,avail=None):
        if prot:
            b['state']='pending'; b['avail']=avail
        else:
            b['state']='free'; b['tag']=None; self._merge(b)

def init_state(A, seed, live):
    """random initial cache: some segments with allocated persistent blocks and free holes; plus init B allocated"""
    if seed is None:
        b=A.malloc(SB,-1,('B','init')); live[('B','init')]=b; return
    rng=random.Random(seed)
    nseg=rng.randint(1,6)
    for _ in range(nseg):
        seg=A.newseg(20*MB)
    # carve random allocations
    sizes=[SB,SB,SB,INB,TOKB,rnd(1500000),rnd(2000000),3*MB,SB]
    tmp=[]
    for i in range(rng.randint(5,40)):
        sz=rng.choice(sizes)
        b=A.malloc(sz,-1,('init',i)); tmp.append(b)
    rng.shuffle(tmp)
    # free a random subset
    for b in tmp[:rng.randint(0,len(tmp))]:
        A.free(b)
    b=A.malloc(SB,-1,('B','init')); live[('B','init')]=b

def simulate(r, seed=None, tokfull_free='fwd', ev_cache={}):
    key=(r,tokfull_free)
    if key not in ev_cache: ev_cache[key]=build_events(r,tokfull_free)
    recs,ev=ev_cache[key]
    A=Alloc(); live={}; writes=[]; gfree={}; Bord=[]
    init_state(A,seed,live)
    Bord.append(('B','init'))
    for t,o,kind,kw in ev:
        if kind=='alloc':
            b=A.malloc(kw['size'],t,kw['tag'])
            live[kw['tag']]=b
            writes.append((b['addr'],b['size'],kw['tag'],kw['writer'],t))
            if kw['tag'][0]=='B': Bord.append(kw['tag'])
        elif kind=='free':
            b=live.pop(kw['tag'])
            if 'copy' in kw: gfree[kw['tag']]=(b['addr'],b['size'],t,kw['copy'])
            A.free(b,kw.get('prot',False),kw.get('avail'))
        elif kind=='freeB_old':
            k=Bord.pop(0)
            b=live.pop(k)
            A.free(b,kw.get('prot',False),kw.get('avail'))
    return recs,writes,gfree

def judge(writes,gfree):
    res={}
    for tag,(addr,size,tf,c) in gfree.items():
        verdict='C'; who=None
        for (a,sz,wt,writer,ta) in writes:
            if ta<=tf or writer is None or wt[0]=='flat': continue
            if a>=addr+size or a+sz<=addr: continue
            if hb(c,writer) or c['t_end_us']<=writer['t_start_us']: continue
            v='W' if (hb(writer,c) or writer['t_end_us']<=c['t_start_us']) else '?'
            if v=='W' or verdict=='C':
                verdict=v; who=(wt,writer['seq'])
            if v=='W': break
        res[tag]=(verdict,who)
    return res

if __name__=='__main__':
    r=int(sys.argv[1]); seed=None if sys.argv[2]=='none' else int(sys.argv[2])
    recs,writes,gfree=simulate(r,seed)
    res=judge(writes,gfree)
    for tag,(v,who) in sorted(res.items(), key=lambda kv:(kv[0][1],NAMES.index(kv[0][2]))):
        print(tag[1],tag[2],v,who)
