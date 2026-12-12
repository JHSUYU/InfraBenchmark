import sys
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/work')
from layout import *
from extract import extract

MODEL=sys.argv[1] if len(sys.argv)>1 else 'M1'   # M1: every new buffer reuses previous; M2: only after multi-span chunk
LNWB=tuple(sys.argv[2].split(',')) if len(sys.argv)>2 else ('weight','bias')
LINBW=tuple(sys.argv[3].split(',')) if len(sys.argv)>3 else ('bias','weight')
EQ=sys.argv[4] if len(sys.argv)>4 else 'overlap'  # how to treat end==start
order=push_order(LNWB,LINBW)
CH=chunks(order)
LAY=[chunk_layout(c) for c in CH]

def rel(P,X):
    """position of push copy P relative to op X: 'before','after','overlap'"""
    if EQ=='overlap':
        if P['t_end_us']<X['t_start_us']: return 'before'
        if X['t_end_us']<P['t_start_us']: return 'after'
    else:
        if P['t_end_us']<=X['t_start_us']: return 'before'
        if X['t_end_us']<=P['t_start_us']: return 'after'
    return 'overlap'

eqcases=[]
def rel2(P,X,tag):
    a=rel(P,X)
    if P['t_end_us']==X['t_start_us'] or X['t_end_us']==P['t_start_us']:
        eqcases.append(tag)
    return a

# status helpers
def comb(a,b):
    if 'wrong' in (a,b): return 'wrong'
    if 'unk' in (a,b): return 'unk'
    return 'ok'

results={}  # (r,s) -> dict hand[(k,param)] -> list of (lo,hi,status) in buffer offsets ; post similarly
for r in range(4):
    steps=extract(r)
    for s,st in steps.items():
        if s==1: continue
        chs=st['chunks']
        assert len(chs)==10
        # map ops
        info=[]
        for k in range(10):
            lay,spans,n=LAY[k]
            c=chs[k]
            assert len(c['push'])==(len(lay) if k<9 else 0), (r,s,k)
            pushes={lay[i][0]:c['push'][i] for i in range(len(c['push']))}
            ops=c['s20']
            D=ops[0]; assert D['name']=='aten::div_'
            multi=len(spans)>1
            idx=1
            K=None
            if multi:
                K=ops[1]; assert K['name']=='aten::cat'; idx=2
            mine=[sp for sp in spans if sp[0]==r]
            cbs=[]
            if multi:
                for sp in mine:
                    cbs.append((sp,ops[idx])); idx+=1
            owned=[(p,o,sz) for (p,o,sz) in lay if any(own[0]==r for own in owners(p))]
            kos=[]
            for (p,o,sz) in owned:
                kos.append(((p,o,sz),ops[idx])); idx+=1
            assert idx==len(ops),(r,s,k,idx,len(ops))
            info.append(dict(lay=lay,spans=spans,n=n,pushes=pushes,D=D,K=K,N=c['nccl'],multi=multi,cbs=cbs,kos=kos,mine=mine))
        hand={}  # (k,param)-> worst status
        post={}
        notes=[]
        def upd(d,key,stt,why):
            d[key]=comb(d.get(key,'ok'),stt)
            if stt!='ok': notes.append((key,stt,why))
        for k in range(9):
            I=info[k]; J=info[k+1]
            if k+1>=9: continue  # no pushes after flush 9 (chunk 10 is oversize)
            if MODEL=='M2' and not I['multi']: continue
            # for each push q in chunk k+1 overlapping [0,n_k)
            for (q,qo,qs) in J['lay']:
                a=qo; b=min(qo+qs,I['n'])
                if a>=b: continue
                P=J['pushes'][q]
                # split by chunk k params and by spans
                cuts={a,b}
                for (p,o,sz) in I['lay']:
                    for x in (o,o+sz):
                        if a<x<b: cuts.add(x)
                for sp in I['spans']:
                    for x in sp[1:]:
                        if a<x<b: cuts.add(x)
                cuts=sorted(cuts)
                for lo,hi in zip(cuts,cuts[1:]):
                    # chunk k param at lo
                    pk=[p for (p,o,sz) in I['lay'] if o<=lo<o+sz][0]
                    po=[o for (p,o,sz) in I['lay'] if p==pk][0]
                    cb=[op for (sp,op) in I['cbs'] if sp[1]<=lo<sp[2]]
                    ownedel=bool(cb) if I['multi'] else any(sp[1]<=lo<sp[2] for sp in I['mine'])
                    ko=[op for ((p,o,sz),op) in I['kos'] if p==pk]
                    tag=(r,s,k+1,pk,q)
                    seq=[('D',I['D'])]
                    if I['multi']: seq.append(('K',I['K']))
                    else: seq.append(('N',I['N']))
                    if cb: seq.append(('CB',cb[0]))
                    if ko and ownedel: seq.append(('KO',ko[0]))
                    rels=[(nm,rel2(P,X,tag+(nm,))) for nm,X in seq]
                    # possible gaps
                    lo_g=sum(1 for nm,x in rels if x=='after')
                    # first index that is definitely after P
                    hi_g=len(rels)
                    for i,(nm,x) in enumerate(rels):
                        if x=='before': hi_g=i; break
                    # sanity: ops after P must be a suffix
                    gaps=list(range(lo_g,hi_g+1))
                    names=[nm for nm,_ in seq]
                    # outcomes per gap: (hand_k, hand_k1, post_k)
                    outs=[]
                    for g in gaps:
                        hk='ok'; hk1='ok'; pk_='ok'
                        if g==0:
                            hk='wrong'; hk1='wrong'
                            if ownedel: pk_='ok'  # input already wrong -> applied wrong anyway via hand
                        elif g==1:
                            hk='wrong'
                            if I['multi']:
                                hk1='wrong' if 'CB' in names else 'ok'
                            else:
                                hk1='wrong'
                        else:
                            # after K or N
                            nm_prev=names[g-1]
                            if I['multi']:
                                if nm_prev=='K':
                                    hk1='wrong' if 'CB' in names else 'ok'
                                elif nm_prev=='CB':
                                    pk_='wrong' if 'KO' in names else 'ok'
                            else:
                                if nm_prev=='N':
                                    pk_='wrong' if 'KO' in names else 'ok'
                        outs.append((hk,hk1,pk_))
                    # special: overlap with N (in-place) handled: gap g-> before/after N both included
                    def agg(vals):
                        vs=set(vals)
                        if vs=={'ok'}: return 'ok'
                        if vs=={'wrong'}: return 'wrong'
                        return 'unk'
                    # for single-span with P overlapping N, add the 'between read and write' possibility: hk ok, hk1 wrong, post ok
                    if (not I['multi']) and dict(rels)['N']=='overlap':
                        outs.append(('ok','wrong','ok'))
                    hk=agg([o[0] for o in outs]); hk1=agg([o[1] for o in outs]); pp=agg([o[2] for o in outs])
                    why=f"P({q})[{P['t_start_us']},{P['t_end_us']}] rels={rels} gaps={gaps}"
                    upd(hand,(k,pk),hk,why)
                    upd(hand,(k+1,q),hk1,why)
                    if ownedel: upd(post,(k,pk),pp,why)
        results[(r,s)]=(hand,post,notes)

def chunk_of(t):
    for k,(lay,spans,n) in enumerate(LAY):
        if any(p==t for p,_,_ in lay): return k
def handed(r,s,t):
    if s<2: return 'not_recorded'
    hand,post,notes=results[(r,s)]
    k=chunk_of(t)
    st=hand.get((k,t),'ok')
    return {'ok':'intact','wrong':'corrupted','unk':'unknown'}[st]
def applied(s,t):
    if s<2: return 'not_recorded'
    k=chunk_of(t)
    st='ok'
    for r in range(4):
        hand,post,notes=results[(r,s)]
        st=comb(st,hand.get((k,t),'ok'))
        st=comb(st,post.get((k,t),'ok'))
    return {'ok':'correct','wrong':'wrong','unk':'unknown'}[st]
if __name__=='__main__':
    import json
    Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/app/questions.json'))
    print('MODEL',MODEL,LNWB,LINBW,EQ)
    for e in Q['handed_over']:
        print('H',e['rank'],e['step'],e['tensor'],handed(e['rank'],e['step'],e['tensor']))
    for e in Q['applied']:
        print('A',e['step'],e['tensor'],applied(e['step'],e['tensor']))
    if '-v' in sys.argv:
        for (r,s),(hand,post,notes) in sorted(results.items()):
            for n in notes: print(r,s,n)
    print('eqcases',len(eqcases))
