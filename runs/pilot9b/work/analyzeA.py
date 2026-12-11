import sys, json
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/work')
from analyze import *
ORD={'intact':0,'unknown':1,'corrupted':2}
def handedA(r,s,T,reuse,verbose=False):
    """reuse: set of k such that bucket k+1 reuses bucket k memory"""
    kb=bucket_of(T); L=layout[kb-1]; a,b=L['pos'][T]
    st='intact'; notes=[]
    C=copy7(r,s,kb,T)
    if (kb-1) in reuse:
        d=sync_roles(r,s,kb-1); Lp=layout[kb-2]
        writers=[('div',0,Lp['n'],d['div'])]
        if (kb-1) in CAT: writers+=[('copyback',x0,x1,op) for x0,x1,op in d['copybacks']]
        else: writers+=[('allreduce',0,Lp['n'],d['ar'])]
        for nm,w0,w1,op in writers:
            if inter(a,b,w0,w1):
                rl=rel(iv(op),iv(C)); x={'before':'intact','after':'corrupted','overlap':'unknown'}[rl]
                notes.append(f"prev {nm} {iv(op)} vs copy {iv(C)} {rl}")
                if ORD[x]>ORD[st]: st=x
    if kb in reuse and kb+1<=9:
        d=sync_roles(r,s,kb); Ln=layout[kb]
        rd=d['cat'] if kb in CAT else d['ar']
        for nm in Ln['params']:
            w0,w1=Ln['pos'][nm]
            if inter(a,b,w0,w1):
                W=copy7(r,s,kb+1,nm); rl=rel(iv(W),iv(rd))
                x={'before':'corrupted','after':'intact','overlap':'unknown'}[rl]
                notes.append(f"next copy {nm} {iv(W)} vs read {iv(rd)} {rl}")
                if ORD[x]>ORD[st]: st=x
    if verbose:
        print(f"  handedA r{r} s{s} {T} => {st}"); [print('    ',n) for n in notes]
    return st
def storedA(r,s,T,reuse,verbose=False):
    kb=bucket_of(T); L=layout[kb-1]; a,b=L['pos'][T]
    st='intact'; notes=[]
    if kb in reuse and kb+1<=9:
        d=sync_roles(r,s,kb); Ln=layout[kb]
        own=[(a+po,a+po+pn) for p,po,pn in owners(T) if p==r]
        K=d['keeps'][T]
        for oa,ob in own:
            if kb in CAT:
                wr=[(x0,x1,op) for x0,x1,op in d['copybacks'] if inter(oa,ob,x0,x1)]
            else:
                wr=[(0,layout[kb-1]['n'],d['ar'])]
            for nm in Ln['params']:
                w0,w1=Ln['pos'][nm]
                if not inter(oa,ob,w0,w1): continue
                W=copy7(r,s,kb+1,nm)
                for x0,x1,CB in wr:
                    if not inter(max(oa,w0),min(ob,w1),x0,x1): continue
                    r1=rel(iv(W),iv(CB)); r2=rel(iv(W),iv(K))
                    if r1=='before' or r2=='after': x='intact'
                    elif r1=='after' and r2=='before': x='corrupted'
                    else: x='unknown'
                    notes.append(f"next copy {nm} {iv(W)} vs writer {iv(CB)} {r1} keep {iv(K)} {r2} -> {x}")
                    if ORD[x]>ORD[st]: st=x
    if verbose:
        print(f"  storedA r{r} s{s} {T} => {st}"); [print('    ',n) for n in notes]
    return st
def appliedA(s,T,reuse,verbose=False):
    hs=[handedA(r,s,T,reuse,verbose) for r in range(4)]
    ss=[storedA(r,s,T,reuse,verbose) for r,_,_ in owners(T)]
    a=hs+ss
    return 'wrong' if 'corrupted' in a else 'unknown' if 'unknown' in a else 'correct'
if __name__=='__main__':
    mode=sys.argv[1]
    reuse = set(range(1,9)) if mode=='A' else set(CAT)
    v = len(sys.argv)>2
    q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot9b/app/questions.json'))
    for e in q['handed_over']:
        if e['step']<2: print(e,'not_recorded'); continue
        print(e, handedA(e['rank'],e['step'],e['tensor'],reuse,v))
    for e in q['applied']:
        if e['step']<2: print(e,'not_recorded'); continue
        print(e, appliedA(e['step'],e['tensor'],reuse,v))
