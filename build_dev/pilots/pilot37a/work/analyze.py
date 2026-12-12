import sys, json
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from build import *
DATA={r:build(r) for r in range(4)}
INTACT,UNK,CORR=0,1,2
def before(a,b):   # a definitely finished before b started
    return a['t_end_us'] <= b['t_start_us']
def overlaps(a,b):
    return not before(a,b) and not before(b,a)

def reuse(model, r, step, k):
    """does buffer of bucket k+1 reuse the memory of bucket k on rank r?"""
    if k+1>=len(BK) or not BK[k+1][0]: return False
    S=DATA[r][step]; f=S['fl'][k]
    if f['multi']: return True
    if model=='N': return True
    if model=='P': return False
    if model=="P'":
        first=S['push'][BK[k+1][0][0]]
        return f['ar']['t_end_us'] < first['t_submit_us']
def pieces(lo,hi,cuts):
    pts=sorted(set([lo,hi]+[c for c in cuts if lo<c<hi]))
    return list(zip(pts[:-1],pts[1:]))
def writes_of_flush(r,step,k):
    """s20/s16 ops of flush k that write buffer k: list of (op, lo, hi)"""
    f=DATA[r][step]['fl'][k]; pl,ov=BK[k]; n=sum(size[p] for p in pl)
    W=[(f['div'],0,n)]
    if not f['multi']: W.append((f['ar'],0,n))
    for role,op in f['roles']:
        if role[0]=='CB': W.append((op,role[1],role[2]))
    return W
def reads_of_flush(r,step,k):
    f=DATA[r][step]['fl'][k]; pl,ov=BK[k]; n=sum(size[p] for p in pl)
    return f['div'], (f['cat'] if f['multi'] else f['ar'])
def pushes_in(r,step,k,lo,hi):
    """pushes of bucket k overlapping buffer range [lo,hi)"""
    out=[]
    o=0
    for q in BK[k][0]:
        a,b=o,o+size[q]
        if a<hi and b>lo: out.append((q,DATA[r][step]['push'][q],max(a,lo),min(b,hi)))
        o=b
    return out
def handed(model,r,step,T,detail=False):
    k=bucket_of(T); off=buf_off(T); lo,hi=off,off+size[T]
    status=INTACT; notes=[]
    WT=DATA[r][step]['push'][T]
    # write side: previous flush k-1 writes after our push?
    if k>0 and reuse(model,r,step,k-1):
        for (X,a,b) in writes_of_flush(r,step,k-1):
            if a<hi and b>lo:
                if WT['t_end_us']<=X['t_start_us']: s=CORR
                elif WT['t_start_us']>=X['t_end_us']: s=INTACT
                else: s=UNK
                if s: notes.append(('W-side',X['name'],X['seq'],a,b,['I','U','C'][s]))
                status=max(status,s)
    # read side: next bucket pushes before our read
    if reuse(model,r,step,k):
        div,rd=reads_of_flush(r,step,k)
        for (q,Wq,a,b) in pushes_in(r,step,k+1,lo,hi):
            if Wq['t_start_us']>=rd['t_end_us']: s=INTACT
            elif Wq['t_end_us']<=rd['t_start_us'] and (before(Wq,div) or before(div,Wq)): s=CORR
            else: s=UNK
            if s: notes.append(('R-side',q,Wq['seq'],a,b,['I','U','C'][s]))
            status=max(status,s)
    return (status,notes) if detail else status
def applied(model,step,T,detail=False):
    k=bucket_of(T); off=buf_off(T)
    status=INTACT; notes=[]
    for r in range(4):
        s,n=handed(model,r,step,T,True)
        if s: notes.append(('handed',r,['I','U','C'][s],n))
        status=max(status,s)
    for o in owners(T):
        a0,b0=owned_range(T,o); lo,hi=off+a0,off+b0
        f=DATA[o][step]['fl'][k]
        KC=[op for role,op in f['roles'] if role[0]=='KC' and role[1]==T][0]
        if f['multi']:
            CBs=[(op,role[1],role[2]) for role,op in f['roles'] if role[0]=='CB' and role[1]<hi and role[2]>lo]
            last_w=CBs  # writes of avg into our range
        else:
            last_w=[(f['ar'],lo,hi)]
        if reuse(model,o,step,k):
            for (q,Wq,a,b) in pushes_in(o,step,k+1,lo,hi):
                for (X,xa,xb) in last_w:
                    if not (xa<b and xb>a): continue
                    if Wq['t_end_us']<=X['t_start_us'] or Wq['t_start_us']>=KC['t_end_us']: s=INTACT
                    elif Wq['t_start_us']>=X['t_end_us'] and Wq['t_end_us']<=KC['t_start_us']: s=CORR
                    else: s=UNK
                    if s: notes.append(('KC',o,q,Wq['seq'],X['name'],X['seq'],KC['seq'],['I','U','C'][s]))
                    status=max(status,s)
    return (status,notes) if detail else status
if __name__=='__main__':
    Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/app/questions.json'))
    for model in ['P',"P'",'N']:
        print('MODEL',model)
        for e in Q['handed_over']:
            if e['step']<2: print('  H',e,'not_recorded'); continue
            s,n=handed(model,e['rank'],e['step'],e['tensor'],True)
            print('  H',e,['intact','unknown','corrupted'][s],n)
        for e in Q['applied']:
            if e['step']<2: print('  A',e,'not_recorded'); continue
            s,n=applied(model,e['step'],e['tensor'],True)
            print('  A',e,['correct','unknown','wrong'][s])
            for x in n: print('       ',x)
