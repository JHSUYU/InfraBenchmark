import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import load, build, hb
from parse import parse, queue_sim, NAMES, numel, S
MB=1048576
def rnd(n): return ((n+511)//512)*512
SB=rnd(S*4)

def find_prev_s7(recs, idx, names, k=1):
    """walk back from idx, return list of last s7 ops"""
    out=[]
    j=idx-1
    while j>=0 and len(out)<k:
        x=recs[j]
        if x['type']=='op' and x['stream']==7 and (names is None or x['name'] in names): out.append(x)
        j-=1
    return out

def build_events(r):
    recs,pushes,flushes=parse(r)
    build(recs)
    acts,_=queue_sim()
    nsteps=len(pushes)//82
    seqidx={x['seq']:i for i,x in enumerate(recs)}
    ev=[]  # (time, order, kind, payload)
    order=[0]
    def add(t,kind,**kw):
        order[0]+=1
        ev.append((t,order[0],kind,kw))
    # step-level markers
    nll_f=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::nll_loss_forward']
    fe=[i for i,x in enumerate(recs) if x['type']=='op' and x['name']=='aten::_foreach_add_']
    fi=0
    for s in range(nsteps):
        i0=nll_f[s]
        # backward start: first s7 'aten::mul' after mean after nll forward
        j=i0+1
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::mean'): j+=1
        j+=1
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::mul'): j+=1
        tb=recs[j]['t_submit_us']-0.5
        add(tb,'alloc',size=SB,tag=('B',s,'buf0'),writer=None)
        add(tb+0.01,'freeB',prot=False)
        # M_tok: first two mm after _log_softmax_backward_data
        while not (recs[j]['type']=='op' and recs[j]['name']=='aten::_log_softmax_backward_data'): j+=1
        mms=[]
        while len(mms)<2:
            j+=1
            if recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::mm': mms.append(recs[j])
        add(mms[1]['t_submit_us'],'alloc',size=rnd(327680*4),tag=('Mtok',s),writer=mms[1])
        # step 0 forward: tok sync gather
        if s==0:
            # s7 copy_ just before the s7-issued AG before nll
            k=i0
            while not (recs[k]['type']=='event_record' and recs[k]['stream']==7 and recs[k+1]['type']=='event_wait' and recs[k+1]['stream']==14): k-=1
            cp=find_prev_s7(recs,k,['aten::copy_'])[0]
            add(cp['t_submit_us']-0.5,'alloc',size=rnd(327680*4),tag=('tokfull',0),writer=cp)
            add(recs[i0]['t_submit_us']+0.5,'freetag',tag=('tokfull',0),prot=False)
        # pushes
        for k in range(82):
            p=pushes[s*82+k]; name=NAMES[k]; fb,copied,fa=acts[k]
            prec=p['rec']; pidx=p['idx']
            if name.endswith('fc1.weight') or name.endswith('fc2.weight'):
                cp=find_prev_s7(recs,pidx,['aten::copy_'])[0]
                mm=find_prev_s7(recs,pidx,['aten::mm'],2)[1]
                add(mm['t_submit_us'],'alloc',size=SB,tag=('M',s,name),writer=mm)
                add(cp['t_submit_us'],'alloc',size=SB,tag=('G',s,name),writer=cp)
            if name.endswith('in_proj_weight'):
                cats=find_prev_s7(recs,pidx,['aten::cat'],2)
                wcat=cats[0]  # the later one
                add(wcat['t_submit_us'],'alloc',size=rnd(307200*4),tag=('Gin',s,name),writer=wcat)
            if name=='tok.weight':
                cp=find_prev_s7(recs,pidx,['aten::copy_'])[0]
                emb=find_prev_s7(recs,pidx,['aten::embedding_dense_backward'])[0]
                ad=find_prev_s7(recs,pidx,['aten::add'])[0]
                add(emb['t_submit_us'],'alloc',size=rnd(327680*4),tag=('emb',s),writer=emb)
                add(ad['t_submit_us'],'alloc',size=rnd(327680*4),tag=('addres',s),writer=ad)
                add(ad['t_submit_us']+0.1,'freetag',tag=('Mtok',s),prot=False)
                add(ad['t_submit_us']+0.2,'freetag',tag=('emb',s),prot=False)
                add(cp['t_submit_us'],'alloc',size=rnd(327680*4),tag=('Gtok',s),writer=cp)
            # flush-before
            fl_iter=[]
            if fb is not None: fl_iter.append(('fb',fb))
            if fa is not None: fl_iter.append(('fa',fa))
            for kind,params in fl_iter:
                f=flushes[fi]; fi+=1
                T=f['rec']['t_us']; av=f['last']['t_end_us']
                if kind=='fb': assert f['recidx']<pidx, (r,s,k,name)
                else: assert f['idx']>pidx
                used=any(numel(x)<=S for x in params)
                if used:
                    add(T,'freeB',prot=True,avail=av)
                    add(T+0.01,'alloc',size=SB,tag=('B',s,name,kind),writer=None)
                else:
                    tg=('Gin',s,name) if 'in_proj' in name else ('Gtok',s)
                    add(T,'freetag',tag=tg,prot=True,avail=av)
                if kind=='fb' and copied and (name.endswith('fc1.weight') or name.endswith('fc2.weight')):
                    pass
            if copied and (name.endswith('fc1.weight') or name.endswith('fc2.weight')):
                c=p['first22']; assert c['name']=='aten::copy_'
                # G freed at copy submit (between fb and fa)
                add(c['t_submit_us']+0.05,'freetag',tag=('G',s,name),prot=False,copy=c)
            if name.endswith('fc1.weight') or name.endswith('fc2.weight'):
                f=flushes[fi-1]
                add(f['rec']['t_us']+0.05,'freetag',tag=('M',s,name),prot=False)
            if name=='tok.weight':
                f=flushes[fi-1]
                add(f['rec']['t_us']+0.05,'freetag',tag=('addres',s),prot=False)
        # step flatten
        stepcat=find_prev_s7(recs,fe[s],['aten::cat'])[0]
        add(stepcat['t_submit_us'],'alloc',size=rnd(1565520*4),tag=('flat',s),writer=stepcat)
        j=fe[s]+1
        while not (recs[j]['type']=='op' and recs[j]['stream']==7 and recs[j]['name']=='aten::copy_'): j+=1
        add(recs[j]['t_submit_us']+0.5,'freetag',tag=('flat',s),prot=False)
    ev.sort(key=lambda e:(e[0],e[1]))
    return recs,ev

class Alloc:
    def __init__(self,init_free=()):
        self.blocks=[]  # dicts: addr,size,state,avail,tag,seg
        self.nextseg=0
        for (a,sz) in init_free:
            self.blocks.append(dict(addr=a,size=sz,state='free',avail=None,tag=None,seg=a))
            self.nextseg=max(self.nextseg,a+sz)
        self.history=[]
    def _sorted(self): self.blocks.sort(key=lambda b:b['addr'])
    def _merge(self,b):
        self._sorted()
        i=self.blocks.index(b)
        # merge with next
        if i+1<len(self.blocks):
            n=self.blocks[i+1]
            if n['state']=='free' and n['seg']==b['seg'] and b['addr']+b['size']==n['addr']:
                b['size']+=n['size']; self.blocks.pop(i+1)
        if i>0:
            p=self.blocks[i-1]
            if p['state']=='free' and p['seg']==b['seg'] and p['addr']+p['size']==b['addr']:
                p['size']+=b['size']; self.blocks.pop(i); b=p
        return b
    def process(self,t):
        for b in list(self.blocks):
            if b in self.blocks and b['state']=='pending' and b['avail']<=t:
                b['state']='free'; b['tag']=None
                self._merge(b)
    def malloc(self,size,t,tag):
        self.process(t)
        cands=[b for b in self.blocks if b['state']=='free' and b['size']>=size]
        if not cands:
            segsz=20*MB if size<10*MB else ((size+2*MB-1)//(2*MB))*2*MB
            nb=dict(addr=self.nextseg,size=segsz,state='free',avail=None,tag=None,seg=self.nextseg)
            self.nextseg+=segsz+ (1<<30)
            self.blocks.append(nb); cands=[nb]
        b=min(cands,key=lambda b:(b['size'],b['addr']))
        rem=b['size']-size
        if rem>MB:
            nb=dict(addr=b['addr']+size,size=rem,state='free',avail=None,tag=None,seg=b['seg'])
            self.blocks.append(nb); b['size']=size
        b['state']='alloc'; b['tag']=tag
        self._sorted()
        return b
    def free(self,b,t,prot=False,avail=None):
        if prot and avail is not None:
            b['state']='pending'; b['avail']=avail
        else:
            b['state']='free'; b['tag']=None; self._merge(b)

def simulate(r, init_free=(), verbose=False):
    recs,ev=build_events(r)
    A=Alloc(init_free)
    live={}   # tag -> block
    curB=None
    writes=[]  # (addr,size,tag,writer,t_alloc)
    gfree={}   # tag -> (addr,size,t_free,copy)
    for t,o,kind,kw in ev:
        if kind=='alloc':
            b=A.malloc(kw['size'],t,kw['tag'])
            live[kw['tag']]=b
            if kw['tag'][0]=='B':
                newB=b
            writes.append((b['addr'],b['size'],kw['tag'],kw['writer'],t))
            if kw['tag'][0]=='B':
                curB_pending=b
        if kind=='freeB':
            # free current B (the B allocated before the most recent B alloc)
            pass
        if kind=='freetag':
            b=live.pop(kw['tag'])
            if kw['tag'][0]=='G' and 'copy' in kw:
                gfree[kw['tag']]=(b['addr'],b['size'],t,kw['copy'])
            A.free(b,t,kw.get('prot',False),kw.get('avail'))
        if kind=='freeB':
            # find the oldest live B
            Bs=[k for k in live if k[0]=='B']
            # current B = most recently allocated B before this free -> the live one (only one live normally)
            # when buf0 alloc happens first then freeB frees the older one
            # choose the B allocated earliest among live
            k=min(Bs,key=lambda k:[w[4] for w in writes if w[2]==k][-1])
            b=live.pop(k)
            A.free(b,t,kw.get('prot',False),kw.get('avail'))
    return recs,writes,gfree

def judge(recs,writes,gfree):
    res={}
    for tag,(addr,size,tf,c) in gfree.items():
        verdict='C'; who=None
        for (a,sz,wt,writer,ta) in writes:
            if ta<=tf: continue
            if a>=addr+size or a+sz<=addr: continue
            # overlapping allocation after free
            if writer is None or wt[0]=='flat':  # B (written on s22 in order) / flat (after sync)
                continue
            if hb(c,writer) or c['t_end_us']<=writer['t_start_us']:
                continue
            if writer['t_end_us']<=c['t_start_us']:
                v='W'
            else: v='?'
            if v=='W' or (v=='?' and verdict=='C'):
                verdict=v; who=(wt,writer['seq'],writer['t_start_us'],writer['t_end_us'])
            if v=='W': break
        res[tag]=(verdict,who)
    return res

if __name__=='__main__':
    r=int(sys.argv[1])
    recs,writes,gfree=simulate(r)
    res=judge(recs,writes,gfree)
    for tag,(v,who) in sorted(res.items(), key=lambda kv:(kv[0][1],kv[0][2])):
        print(tag[1],tag[2],v,who)
