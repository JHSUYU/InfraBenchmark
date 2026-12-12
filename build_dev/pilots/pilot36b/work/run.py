import sys, json
sys.path.insert(0,'.')
from sim import Pool, Blk, SEG
from alloc_events import build, SZ_FC

def init_pool(variant):
    P=Pool(addr_dir=-1 if variant.endswith('rev') else 1)
    v=variant.replace('rev','')
    def place(seglayout):
        # seglayout list of (name or None for free, size)
        seg=P.new_segment(sum(sz for _,sz in seglayout))
        blocks=[]; ptr=seg.ptr
        for nm,sz in seglayout:
            b=Blk(ptr,sz,seg.seg); ptr+=sz
            if blocks: blocks[-1].next=b; b.prev=blocks[-1]
            blocks.append(b)
            if nm is None: P._ins(b)
            else: b.alloc=True; b.name=nm; P.byname[nm]=b
        return blocks
    if v=='A':
        place([('B_init',SZ_FC),(None,SEG-SZ_FC)])
    elif v=='B':
        place([('P1',6262080),('P2',6262080),('B_init',SZ_FC),('P3',6262080),('P4',SEG-3*6262080-SZ_FC)])
    elif v=='C':
        place([(None,SEG)])
        place([('P1',6262080),('P2',6262080),('B_init',SZ_FC),('P3',6262080),('P4',SEG-3*6262080-SZ_FC)])
    elif v=='R':
        place([('P1',6262272),('P2',6262272),('B_init',SZ_FC),('P3',SEG-2*6262272-SZ_FC)])
    elif v=='RL':
        place([(None,SEG)])
        place([('P1',6262272),('P2',6262272),('B_init',SZ_FC),('P3',SEG-2*6262272-SZ_FC)])
    elif v=='E':
        place([('P1',6262080),(None,SZ_FC*3),('B_init',SZ_FC),(None,SEG-6262080-4*SZ_FC)])
    return P

def run(r, variant, verbose=False):
    recs,ev,reads=build(r)
    P=init_pool(variant)
    # rename B_init as prevB of step 0: build() frees prevB only from step>=1; so free B_init at step0 start
    first_alloc=[e for e in ev if e[2]=='alloc'][0]
    gfree={}  # G name -> (ptr,size,host_t)
    allocs=[]
    freed_init=False
    for (t,o,kind,kw) in ev:
        if kind=='alloc':
            b=P.malloc(kw['name'],kw['size'],t)
            allocs.append((kw['name'],b.ptr,kw['size'],t,kw['writer']))
            if not freed_init and kw['name']=='s0_B0':
                P.free('B_init',t+0.0001); freed_init=True
        elif kind=='free':
            b=P.byname[kw['name']]
            if '_G_' in kw['name']: gfree[kw['name']]=(b.ptr,1146880,t)
            P.free(kw['name'],t)
        elif kind=='free_pending':
            P.free_pending(kw['name'],t,kw['complete'])
    res={}
    for (s,n,ci) in reads:
        gname=f's{s}_G_{n}'
        ptr,size,tf=gfree[gname]
        c=recs[ci]
        status='correct'; hits=[]
        for (nm,p,sz,ta,w) in allocs:
            if ta<=tf or w is None: continue
            if p<ptr+size and ptr<p+sz:
                op=recs[w]
                if op['t_end_us']<c['t_start_us']: hits.append((nm,'before',max(p,ptr)-ptr,min(p+sz,ptr+size)-ptr)); status='wrong'
                elif op['t_start_us']>c['t_end_us']: pass
                else:
                    hits.append((nm,'overlap')); 
                    if status=='correct': status='unknown'
        res[(r,s,n)]=(status,hits)
    return res

if __name__=='__main__':
    Q=json.load(open('../app/questions.json'))
    for variant in sys.argv[1:]:
        print('== variant',variant)
        allres={}
        for r in range(4): allres.update(run(r,variant))
        for e in Q['local_gradient']:
            st,h=allres[(e['rank'],e['step'],e['tensor'])] if 'in_proj' not in e['tensor'] else ('correct(not copied)',[])
            print('  LG',e,st,h[:3])
        for e in Q['applied']:
            sts=[allres[(r,e['step'],e['tensor'])][0] for r in range(4)]
            print('  AP',e,sts)
        # summary of wrong counts
        import collections
        c=collections.Counter(v[0] for v in allres.values()); print('  totals',c)
