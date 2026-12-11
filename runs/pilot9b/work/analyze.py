import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from parse import *
from model import *
from extract import extract, owned_by

CAT={k+1 for k,L in enumerate(layout) if len(L['spans'])>1 and k+1<10}
DATA={r:extract(r)[0] for r in range(4)}

def bucket_of(T):
    for k,L in enumerate(layout):
        if T in L['pos']: return k+1
def iv(x): return (x['t_start_us'],x['t_end_us'])
def rel(a,b):
    """a,b intervals. return 'before' if a ends before b starts, 'after' if a starts after b ends, else 'overlap'"""
    if a[1] < b[0]: return 'before'
    if a[0] > b[1]: return 'after'
    return 'overlap'
def inter(a0,a1,b0,b1): return max(a0,b0) < min(a1,b1)

def sync_roles(r,s,k):
    """return dict: div, cat, ar, copybacks [(span_start,span_end,op)], keeps {name:op}"""
    f=DATA[r][s][k]; L=layout[k-1]
    ops=f['ops20']
    d={}
    d['div']=[x for x in ops if x['name']=='aten::div_'][0]
    cats=[x for x in ops if x['name']=='aten::cat']; d['cat']=cats[0] if cats else None
    d['ar']=[x for x in ops if x['name']=='nccl::all_reduce'][0]
    cps=[x for x in ops if x['name']=='aten::copy_' and x['stream']==20]
    multi=len(L['spans'])>1
    cb=[(st,st+n) for p,st,n in L['spans'] if p==r] if multi else []
    ow=[nm for nm in L['params'] if owned_by(r,nm)]
    assert len(cps)==len(cb)+len(ow),(r,s,k)
    d['copybacks']=[(a,b,cps[i]) for i,(a,b) in enumerate(cb)]
    d['keeps']={nm:cps[len(cb)+i] for i,nm in enumerate(ow)}
    return d
def copy7(r,s,k,name):
    L=layout[k-1]
    i=L['params'].index(name)
    return DATA[r][s][k]['copies7'][i]

def handed(r,s,T,verbose=False):
    kb=bucket_of(T); L=layout[kb-1]; a,b=L['pos'][T]
    status='intact'; notes=[]
    def worse(st):
        nonlocal status
        order={'intact':0,'unknown':1,'corrupted':2}
        if order[st]>order[status]: status=st
    C=copy7(r,s,kb,T)
    # (a) previous bucket cat-path -> its flush ops write into same memory
    if kb-1 in CAT:
        d=sync_roles(r,s,kb-1); Lp=layout[kb-2]
        writers=[('div',0,Lp['n'],d['div'])]+[('copyback',x0,x1,op) for x0,x1,op in d['copybacks']]
        for nm,w0,w1,op in writers:
            if inter(a,b,w0,w1):
                rl=rel(iv(op),iv(C))
                st={'before':'intact','after':'corrupted','overlap':'unknown'}[rl]
                notes.append(f"prevB{kb-1} {nm}[{w0},{w1}) {iv(op)} vs copy {iv(C)} -> {rl}")
                worse(st)
    # (b) own bucket cat-path -> next bucket copies may overwrite before cat reads
    if kb in CAT and kb+1<=9:
        d=sync_roles(r,s,kb); Ln=layout[kb]
        for nm in Ln['params']:
            w0,w1=Ln['pos'][nm]
            if inter(a,b,w0,w1):
                W=copy7(r,s,kb+1,nm)
                rl=rel(iv(W),iv(d['cat']))
                st={'before':'corrupted','after':'intact','overlap':'unknown'}[rl]
                notes.append(f"nextB{kb+1} copy {nm}[{w0},{w1}) {iv(W)} vs cat {iv(d['cat'])} (div {iv(d['div'])}) -> {rl}")
                worse(st)
    if verbose:
        print(f"  handed r{r} s{s} {T} B{kb} [{a},{b}) copy={iv(C)} => {status}")
        for n_ in notes: print('     ',n_)
    return status

def stored(r,s,T,verbose=False):
    """owner r's stored averaged value of T (its owned portion)"""
    kb=bucket_of(T); L=layout[kb-1]; a,b=L['pos'][T]
    status='intact'; notes=[]
    if kb in CAT and kb+1<=9:
        d=sync_roles(r,s,kb); Ln=layout[kb]
        # owner's portion
        own=[(a+po,a+po+pn) for p,po,pn in owners(T) if p==r]
        K=d['keeps'][T]
        for (oa,ob) in own:
            cbs=[(x0,x1,op) for x0,x1,op in d['copybacks'] if inter(oa,ob,x0,x1)]
            for nm in Ln['params']:
                w0,w1=Ln['pos'][nm]
                if not inter(oa,ob,w0,w1): continue
                W=copy7(r,s,kb+1,nm)
                for x0,x1,CB in cbs:
                    if not inter(max(oa,w0),min(ob,w1),x0,x1): continue
                    r1=rel(iv(W),iv(CB)); r2=rel(iv(W),iv(K))
                    if r1=='before': st='intact'
                    elif r2=='after': st='intact'
                    elif r1=='after' and r2=='before': st='corrupted'
                    else: st='unknown'
                    notes.append(f"nextB{kb+1} copy {nm} {iv(W)} vs copyback[{x0},{x1}) {iv(CB)} {r1}, keep {iv(K)} {r2} -> {st}")
                    order={'intact':0,'unknown':1,'corrupted':2}
                    if order[st]>order[status]: status=st
    if verbose:
        print(f"  stored r{r} s{s} {T} => {status}")
        for n_ in notes: print('     ',n_)
    return status

def applied(s,T,verbose=False):
    hs=[handed(r,s,T,verbose) for r in range(4)]
    own=[p for p,_,_ in owners(T)]
    ss=[stored(r,s,T,verbose) for r in own]
    allst=hs+ss
    if 'corrupted' in allst: return 'wrong'
    if 'unknown' in allst: return 'unknown'
    return 'correct'

if __name__=='__main__':
    q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/app/questions.json'))
    for e in q['handed_over']:
        if e['step']<2: print(e,'not_recorded'); continue
        print(e, handed(e['rank'],e['step'],e['tensor'],True))
    for e in q['applied']:
        if e['step']<2: print(e,'not_recorded'); continue
        print(e, applied(e['step'],e['tensor'],True))
