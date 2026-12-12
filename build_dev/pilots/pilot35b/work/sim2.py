import itertools, json, sys
from events2 import build
from events import S
from alloc import Allocator
from parse import pushes
from names import names
import robust_presets as RP
N=names()
def simulate(r, preset, choice):
    """choice: dict (allocname,pendname)->bool release for ambiguous pairs"""
    recs,ev=build(r)
    A=Allocator()
    if preset is None: A.malloc('F0',S,-1)
    else: preset(A)
    allocs=[]; gpos={}
    for t,kind,args,lo,hi in ev:
        if kind=='alloc':
            name,size,idx,st=args
            # process pending
            keep=[]
            for b in A.pending:
                rel = b.pending<=lo
                if lo<b.pending<=hi:
                    rel = choice.get((name,b.pname),True)
                if rel:
                    b.pending=None; A._free(b)
                else: keep.append(b)
            A.pending=keep
            b=A.malloc(name,size,-1e18)  # no further processing
            allocs.append((t,name,b.seg,b.off,size,idx))
            if name.startswith('G:'): gpos[name]=(b.seg,b.off,size)
        elif kind=='free':
            A.free(args[0],t)
        elif kind=='pfree':
            b=A.byname[args[0]]
            A.pfree(args[0],args[1]); b.pname=args[0]
    return recs,ev,allocs,gpos
def verdicts(r, preset, choice, P):
    recs,ev,allocs,gpos=simulate(r,preset,choice)
    gfree={args[0]:t for t,k,args,lo,hi in ev if k=='free' and args[0].startswith('G:')}
    res={}
    for g,(seg,off,size) in gpos.items():
        _,st,n=g.split(':',2); st=int(st); k=N.index(n)
        i,nxt=P[st*82+k]; C=recs[nxt]; tf=gfree[g]
        verdict='correct'; det=[]
        for (t,name,sg,of,sz,idx) in allocs:
            if t<=tf or sg!=seg or not (of<off+size and of+sz>off): continue
            if name.startswith('F'): det.append(name); continue
            W=recs[idx]
            if W['t_end_us']<=C['t_start_us']: rel='BEFORE'
            elif W['t_start_us']>=C['t_end_us']: rel='after'
            else: rel='OVERLAP'
            det.append((name,rel))
            if rel=='BEFORE': verdict='wrong'; break
            if rel=='OVERLAP' and verdict=='correct': verdict='unknown'
            if rel=='after': break
        res[(st,n)]=(verdict,det[:3])
    return res
def amb_pairs(r):
    recs,ev=build(r)
    pend=[]; amb=[]
    for t,kind,args,lo,hi in ev:
        if kind=='pfree': pend.append((args[0],args[1]))
        if kind=='alloc':
            for n,tc in pend:
                if lo<tc<=hi: amb.append((args[0],n))
            pend=[p for p in pend if p[1]>hi]
    return amb
