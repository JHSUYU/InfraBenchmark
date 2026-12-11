import json,sys
from model import *
from build import build
NAMES='ABCDEFGHIJ'
DATA={r:build(r)[1] for r in range(4)}

def iv(op): return (op['t_start_us'],op['t_end_us'])
def before(a,b): return a[1]<=b[0]   # a entirely before b
def after(a,b): return a[0]>=b[1]

def ar_state(r,st,ci):
    c=DATA[r][st][ci]; n=DATA[r][st][ci+1]
    lastrec=max([d.get('t_us',d.get('t_submit_us')) for d in c['flush_rec']])
    firstP=n['P'][0]['op']['t_submit_us'] if n['P'] else None
    e=c['AR']['t_end_us']
    if firstP is None: return 'none'
    if e<lastrec: return 'done'
    if e>firstP: return 'pend'
    return 'ambig'

def shared(model,r,st,ci):
    """does chunk ci+1's buffer share memory with chunk ci's buffer? returns True/False/None"""
    if ci+1>=9: return False   # J has no buffer
    c=DATA[r][st][ci]
    if model=='a': return True
    if c['C'] is not None: return True
    s=ar_state(r,st,ci)
    return {'done':True,'pend':False,'ambig':None}[s]

def comb(vals):
    # combine element verdicts: 'bad' if any bad, else 'unk' if any unk, else 'ok'
    if 'bad' in vals: return 'bad'
    if 'unk' in vals: return 'unk'
    return 'ok'
def either(v1,v2):
    return v1 if v1==v2 else 'unk'

def p_cover(chunk,x):
    for p in chunk['P']:
        if p['off']<=x<p['off']+p['n']: return p
    return None

def cond1(r,st,ci,x,sh):
    """value written by P_c at x survives chunk ci-1's writes"""
    if ci==0 or not sh: return 'ok'
    prev=DATA[r][st][ci-1]; cur=DATA[r][st][ci]
    P=p_cover(cur,x); pi=iv(P['op'])
    res=[]
    if x<prev['N']:
        D=iv(prev['D'])
        res.append('ok' if before(D,pi) else 'bad' if after(D,pi) else 'unk')
        if prev['C'] is None:  # in place AR writes
            A=iv(prev['AR'])
            res.append('ok' if before(A,pi) else 'bad' if after(A,pi) else 'unk')
    for s,op in prev['B']:
        if s[1]<=x<s[1]+s[2]:
            B=iv(op)
            res.append('ok' if before(B,pi) else 'bad' if after(B,pi) else 'unk')
    return comb(res)

def cond2(r,st,ci,x,sh):
    """chunk ci's read of x (C or AR) is not disturbed by P_{ci+1}"""
    if not sh: return 'ok'
    cur=DATA[r][st][ci]; nxt=DATA[r][st][ci+1]
    Q=p_cover(nxt,x)
    if Q is None: return 'ok'
    qi=iv(Q['op'])
    R=iv(cur['C']) if cur['C'] is not None else iv(cur['AR'])
    if after(qi,R): return 'ok'
    if before(qi,R): return 'bad'
    return 'unk'

def handed(r,st,ci,x,model):
    v=[]
    for part in ('c1','c2'):
        if part=='c1':
            sh=shared(model,r,st,ci-1) if ci>0 else False
            f=lambda s: cond1(r,st,ci,x,s)
        else:
            sh=shared(model,r,st,ci)
            f=lambda s: cond2(r,st,ci,x,s)
        if sh is None: v.append(either(f(True),f(False)))
        else: v.append(f(sh))
    return comb(v)

def kread(r,st,ci,x,model,param):
    """on owner rank r: does K_ci read of x give the AR result?"""
    cur=DATA[r][st][ci]
    sh=shared(model,r,st,ci)
    def f(s):
        if not s: return 'ok'
        nxt=DATA[r][st][ci+1]
        Q=p_cover(nxt,x)
        if Q is None: return 'ok'
        qi=iv(Q['op'])
        K=[iv(op) for n,off,op in cur['K'] if n==param][0]
        if cur['C'] is not None:
            B=[iv(op) for s_,op in cur['B'] if s_[1]<=x<s_[1]+s_[2]][0]
            if before(qi,B) or after(qi,K): return 'ok'
            if after(qi,B) and before(qi,K): return 'bad'
            return 'unk'
        else:
            A=iv(cur['AR'])
            if after(qi,K): return 'ok'
            if before(qi,A): return 'ok'   # AR write overwrites (handed-over handled separately)
            if after(qi,A) and before(qi,K): return 'bad'
            return 'unk'
    if sh is None: return either(f(True),f(False))
    return f(sh)

def find(st,param):
    for ci in range(10):
        c=DATA[0][st][ci]
        if param in c['params']: return ci
def poff(st,ci,param):
    c=DATA[0][st][ci]
    if ci==9: return 0
    return [p['off'] for p in c['P'] if p['param']==param][0]

def elements(lo,hi,step=1):
    return range(lo,hi,step)

def q_handed(r,st,param,model,detail=False):
    ci=find(st,param); o=poff(st,ci,param); n=NUMEL[param]
    vals={}
    for x in range(o,o+n):
        vals[x]=handed(r,st,ci,x,model)
    return summarize(vals,o),ci

def summarize(vals,o):
    # compress into runs
    runs=[];prev=None
    for x in sorted(vals):
        v=vals[x]
        if prev and prev[2]==v and prev[1]==x: prev[1]=x+1
        else:
            prev=[x,x+1,v]; runs.append(prev)
    return comb(list(vals.values())),[(a-o,b-o,v) for a,b,v in runs]

def q_applied(st,param,model):
    ci=find(st,param); o=poff(st,ci,param); n=NUMEL[param]; s0=START[param]
    vals={}
    for x in range(o,o+n):
        flat=s0+(x-o)
        owner=flat//PS
        hv=[handed(r,st,ci,x,model) for r in range(4)]
        kv=kread(owner,st,ci,x,model,param)
        vals[x]=comb(hv+[kv])
    return summarize(vals,o),ci
