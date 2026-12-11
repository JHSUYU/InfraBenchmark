import json
from race import build, status_of
from params import SIZE, owned
Q=json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot11b/app/questions.json'))
RANK={0:0,'ok':0,'unknown':1,'wrong':2}
def elem_status(r):
    """returns dict[(step,mb,name)] -> list of (lo,hi,status) for the A_j read at that micro-batch (relative to part)"""
    res,own_order,segs=build(r)
    out={}
    for step,mb,items in res:
        if items is None: continue
        for j,it in enumerate(items):
            marks=status_of(items,j)
            # values at step0 mb0 are all zeros -> overwrite harmless
            if step==0 and mb==0:
                marks=[(lo,hi,'ok-zero' if st=='wrong' else st+'-zero')+tuple(rest) for (lo,hi,st,*rest) in marks]
            out[(step,mb,it['name'])]=marks
    return out, {n:(so,ne) for n,so,ne in owned(r)}
CACHE={}
def get(r):
    if r not in CACHE: CACHE[r]=elem_status(r)
    return CACHE[r]
def combine(r, step, upto_mb, name):
    """status of the accumulated value after micro-batch upto_mb (0..2) for rank r's part"""
    st,ow=get(r)
    so,ne=ow[name]
    # per-element status via boundaries
    pts={so,so+ne}
    marks=[]
    for mb in range(upto_mb+1):
        for m in st.get((step,mb,name),[]):
            lo,hi,s=m[0],m[1],m[2]
            if s in ('ok-zero',): continue
            if s.endswith('-zero'): s='unknown-but-zero'
            marks.append((lo,hi,s,mb,m[3]))
            pts|={lo,hi}
    pts=sorted(p for p in pts if so<=p<=so+ne)
    worst='correct'
    detail=[]
    for a,b in zip(pts,pts[1:]):
        ss=[m for m in marks if m[0]<=a and b<=m[1]]
        kinds={m[2] for m in ss}
        if 'wrong' in kinds: s='wrong'
        elif 'unknown' in kinds: s='unknown'
        else: s='correct'
        detail.append((a,b,s,[(m[3],m[4],m[2]) for m in ss][:4]))
        if s=='wrong': worst='wrong'
        elif s=='unknown' and worst!='wrong': worst='unknown'
    return worst, detail
if __name__=='__main__':
    for q in Q['kept']:
        w,d=combine(q['rank'],q['step'],q['micro_batch'],q['tensor'])
        print('KEPT',q,w); [print('    ',x) for x in d]
    for q in Q['handed_over']:
        w,d=combine(q['rank'],q['step'],2,q['tensor'])
        print('HAND',q,w); [print('    ',x) for x in d]
    for q in Q['applied']:
        ws=[]
        for r in range(4):
            if q['tensor'] in get(r)[1]:
                w,d=combine(r,q['step'],2,q['tensor']); ws.append((r,w))
                print('   APPL part',r,w); [print('    ',x) for x in d]
        print('APPL',q,ws)
