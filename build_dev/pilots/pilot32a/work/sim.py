import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from events import *

SEG=20971520
MB=1048576
class Alloc:
    def __init__(self):
        self.blocks=[]  # dicts: addr,size,state,tag,seg
        self.next_base=None
        self.tags={}
        self.pending=[]
        self.hist=[]
    def add_segment(self,base,layout):
        # layout: list of (size, state, tag)
        a=base
        for size,state,tag in layout:
            b=dict(addr=a,size=size,state=state,tag=tag,seg=base)
            self.blocks.append(b)
            if tag: self.tags[tag]=b
            a+=size
        self.blocks.sort(key=lambda b:b['addr'])
    def _merge(self,b):
        # merge free block b with neighbours in same segment
        self.blocks.sort(key=lambda x:x['addr'])
        i=self.blocks.index(b)
        # next
        if i+1<len(self.blocks):
            n=self.blocks[i+1]
            if n['seg']==b['seg'] and n['state']=='free' and n['addr']==b['addr']+b['size']:
                b['size']+=n['size']; self.blocks.pop(i+1)
        if i>0:
            p=self.blocks[i-1]
            if p['seg']==b['seg'] and p['state']=='free' and p['addr']+p['size']==b['addr']:
                p['size']+=b['size']; self.blocks.pop(i)
    def process(self,t):
        keep=[]
        for (comp,b) in self.pending:
            if comp<=t:
                b['state']='free'; b['tag']=None; self._merge(b)
            else: keep.append((comp,b))
        self.pending=keep
    def malloc(self,t,size,tag,w,wseq):
        self.process(t)
        cands=[b for b in self.blocks if b['state']=='free' and b['size']>=size]
        if not cands:
            base=self.next_base; self.next_base+=SEG*4
            self.add_segment(base,[(SEG,'free',None)])
            cands=[b for b in self.blocks if b['state']=='free' and b['size']>=size]
        b=min(cands,key=lambda x:(x['size'],x['addr']))
        rem=b['size']-size
        if rem>MB:
            nb=dict(addr=b['addr']+size,size=rem,state='free',tag=None,seg=b['seg'])
            b['size']=size
            self.blocks.append(nb); self.blocks.sort(key=lambda x:x['addr'])
        b['state']='alloc'; b['tag']=tag
        self.tags[tag]=b
        self.hist.append(dict(t=t,addr=b['addr'],req=size,bsize=b['size'],tag=tag,w=w,wseq=wseq))
        return b
    def free(self,t,tag,comp):
        b=self.tags.pop(tag)
        assert b['state']=='alloc',(tag,b)
        b['tag']=None
        if comp is None:
            b['state']='free'; self._merge(b)
        else:
            b['state']='pending'; self.pending.append((comp,b))

def run(r, order='AB', extra_free=None, verbose=False, noT=False, sbsize=None):
    ev,copies,recs,st=build(r)
    # step-0 forward T_flat/T_rep
    s0=[d for d in recs if d['type']=='op' and d['stream']==7]
    first_bwd=[d for d in s0 if d['name']=='aten::nll_loss_backward'][0]
    cps=[d for d in s0 if d['name']=='aten::copy_' and d['seq']<first_bwd['seq']]
    assert len(cps)==5
    tc=[d for d in s0 if d['name']=='aten::_to_copy' and d['kernels'][0].startswith('void at::native::unrolled') ][0]
    ev.append((cps[0]['t_submit_us']-1,0,'alloc',dict(size=T,tag='Tflat',w=(cps[0]['t_start_us'],cps[0]['t_end_us']),wseq=cps[0]['seq'])))
    ev.append((cps[1]['t_submit_us']-1,0,'alloc',dict(size=T,tag='Trep',w=(cps[1]['t_start_us'],cps[4]['t_end_us']),wseq=cps[1]['seq'])))
    ev.append((cps[4]['t_submit_us']+1,1,'free',dict(tag='Tflat',comp=None)))
    ev.append((tc['t_submit_us']-1,1,'free',dict(tag='Trep',comp=None)))
    if noT:
        ev=[e for e in ev if e[3].get('tag') not in ('Tflat','Trep')]
    ev.sort(key=lambda e:(e[0],e[1]))
    A=Alloc()
    Abase,Bbase=(0,SEG*4) if order=='AB' else (SEG*4,0)
    A.add_segment(Abase,[(6262272,'alloc','fp16'),(6262272,'alloc','master'),(G,'alloc','F0'),(20971520-2*6262272-G,'alloc','GP')])
    A.add_segment(Bbase,[(sbsize or SEG,'free',None)])
    A.next_base=SEG*8
    for (t,o,kind,a) in ev:
        if kind=='alloc':
            A.malloc(t,a['size'],a['tag'],a['w'],a['wseq'])
        else:
            A.free(t,a['tag'],a['comp'])
    # victims
    res={}
    frees={a['tag']:t for (t,o,kind,a) in ev if kind=='free'}
    allocs={h['tag']:h for h in A.hist}
    for tag,(cs,ce,cseq,rr,s,name) in copies.items():
        h=allocs[tag]; a0=h['addr']; a1=a0+G; tf=frees[tag]
        status='correct'; why=[]
        for h2 in A.hist:
            if h2['t']<=tf or h2['w'] is None: continue
            b0=h2['addr']; b1=b0+h2['req']
            if b1<=a0 or b0>=a1: continue
            ws,we=h2['w']
            if ws>=ce: continue
            if we<=cs:
                status='wrong'; why.append((h2['tag'],h2['wseq'],'before'))
            else:
                if status!='wrong': status='unknown'
                why.append((h2['tag'],h2['wseq'],'overlap'))
        res[(s,name)]=(status,why,h['addr'])
    return res,A

if __name__=='__main__':
    order=sys.argv[1] if len(sys.argv)>1 else 'AB'
    allres={}
    for r in range(4):
        res,A=run(r,order)
        allres[r]=res
        for k,v in sorted(res.items()):
            if v[0]!='correct': print(r,k,v[0],v[1][:3])
