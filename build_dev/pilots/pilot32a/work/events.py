import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot32a/work')
from parse import *
from parse2 import analyze
from s7pat import steps_s7

FDELAY=0.0
G=1146880; I=1228800; T=1310720; P=6262272
def rnd(x): return (x+511)//512*512

def block_base(b):  # b = block index 5..0 ; idx of fc2 grad-input mm
    return 6+42*(5-b)

def build(r):
    recs,pushes,flushes=analyze(r)
    _,st=steps_s7(r)
    po=push_order()
    ev=[]  # (time, order, kind, dict)
    # s22 ops list for completion computation
    s22=[d for d in recs if d['type']=='op' and d['stream']==22]
    # map seq->index in recs
    def last_s22_end_before(idx):
        # max end of s22 ops with record index < idx
        m=0
        for d in recs[:idx]:
            pass
        return m
    # precompute prefix max of s22 op ends by record index
    pref=[0]*(len(recs)+1)
    m=0
    for i,d in enumerate(recs):
        if d['type']=='op' and d['stream'] in (22,):
            m=max(m,d['t_end_us'])
        pref[i+1]=m
    nsteps=len(st)
    for s in range(nsteps):
        ops=st[s]
        names=[d['name'] for d in ops]
        # sanity checks
        assert names[3]=='aten::mm'
        for b in range(5,-1,-1):
            base=block_base(b)
            assert names[base+1]=='aten::mm' and names[base+5]=='aten::mm' and names[base+36]=='aten::cat',(r,s,b)
        assert names[259-0]=='aten::embedding_dense_backward' or True
        # find embedding_dense_backward index
        ie=names.index('aten::embedding_dense_backward')
        assert names[ie+1]=='aten::add'
        ic=max(i for i,n in enumerate(names) if n=='aten::cat')  # optimizer flatten (last cat)
        ifa=names.index('aten::_foreach_add_')
        def add_alloc(op,size,tag,t=None):
            ev.append((op['t_submit_us'] if t is None else t, 0, 'alloc', dict(size=size,tag=tag,w=(op['t_start_us'],op['t_end_us']),wseq=op['seq'])))
        def add_free(t,tag,comp=None):
            ev.append((t, 1, 'free', dict(tag=tag,comp=comp)))
        add_alloc(ops[3],T,f's{s}.Tlin')
        for b in range(5,-1,-1):
            base=block_base(b)
            add_alloc(ops[base+1],G,f's{s}.b{b}.fc2.G')
            add_alloc(ops[base+5],G,f's{s}.b{b}.fc1.G')
            add_alloc(ops[base+36],I,f's{s}.b{b}.I')
        add_alloc(ops[ie],T,f's{s}.Temb')
        add_alloc(ops[ie+1],T,f's{s}.Tsum')
        add_free(ops[ie+1]['t_submit_us']+0.5,f's{s}.Tlin')
        add_free(ops[ie+1]['t_submit_us']+0.5,f's{s}.Temb')
        add_alloc(ops[ic],P,f's{s}.P')
        # P freed after the reassign copy (first s7 copy_ after foreach) -> approximate with foreach time + small
        add_free(ops[ifa]['t_submit_us']+1.0,f's{s}.P')
    # pushes: G frees at copy submit
    copies={}
    for j,p in enumerate(pushes):
        s=j//82; name=po[j%82]
        if name.endswith('fc1.weight') or name.endswith('fc2.weight'):
            c=recs[p['copy']]
            b=int(name.split('.')[1]); which='fc1' if 'fc1' in name else 'fc2'
            tag=f's{s}.b{b}.{which}.G'
            add_free(c['t_submit_us']+0.5,tag)
            copies[tag]=(c['t_start_us'],c['t_end_us'],c['seq'],r,s,name)
    # flushes
    bs=expected_buckets()
    fcount=0
    for k,f in enumerate(flushes):
        s=k//38; b=bs[k%38]
        # find REC on s22 after last partition copy
        last=f['parts'][-1]
        i=last+1
        while not (recs[i]['type']=='event_record' and recs[i]['stream']==22): i+=1
        t=recs[i]['t_us']; comp=max(pref[i],t)
        used=any(numel_of(p)<=CHUNK for p,_ in b)
        if used:
            ev.append((t+FDELAY,0,'alloc',dict(size=G,tag=f'F{fcount+1}',w=None,wseq=None)))
            ev.append((t+FDELAY+0.1,1,'free',dict(tag=f'F{fcount}',comp=comp)))
            fcount+=1
        if len(b)==1 and b[0][0].endswith('in_proj_weight'):
            blk=int(b[0][0].split('.')[1])
            ev.append((t+FDELAY+0.2,1,'free',dict(tag=f's{s}.b{blk}.I',comp=comp)))
        if len(b)==1 and b[0][0]=='tok.weight':
            ev.append((t+FDELAY+0.2,1,'free',dict(tag=f's{s}.Tsum',comp=comp)))
    ev.sort(key=lambda e:(e[0],e[1]))
    return ev,copies,recs,st

if __name__=='__main__':
    for r in range(4):
        ev,copies,recs,st=build(r)
        print(r,len(ev),len(copies))
