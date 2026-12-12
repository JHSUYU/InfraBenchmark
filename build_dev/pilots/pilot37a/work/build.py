import sys
sys.path.insert(0, '/tmp/claude-15537507/s/895465372081/scratchpad/pilot37a/work')
from layout import *
from parse import *
BK=buckets()   # list of (plist, oversize)
ORDER=[p for p in bwd_order() if p!='tok.weight']
def bucket_of(p):
    for k,(pl,ov) in enumerate(BK):
        if p in pl or p==ov: return k
def buf_off(p):
    k=bucket_of(p); pl,ov=BK[k]; o=0
    for q in pl:
        if q==p: return o
        o+=size[q]
def build(r):
    """returns dict step-> {'push':{param:op}, 'fl':[flush dicts with parsed s20 roles]}"""
    recs,steps=segment(r)
    res={}
    for si,seg in enumerate(steps):
        step=si+1
        # pushes: s7 copy_ before first sync_device
        sd=[i for i,x in enumerate(seg) if x['type']=='sync_device']
        end=sd[0] if sd else len(seg)
        pushes=[x for x in seg[:end] if x['type']=='op' and x['stream']==S7 and x['name']=='aten::copy_']
        fl=flushes_in(seg)
        if si>0:
            assert len(pushes)==76 and len(fl)==10, (r,si,len(pushes),len(fl))
            pmap=dict(zip(ORDER,pushes))
            fmap=dict(zip(range(10),fl))
        else:
            pmap=dict(zip(ORDER[-len(pushes):],pushes))
            fmap=dict(zip(range(10-len(fl),10),fl))
        # assign s20 roles
        for k,f in fmap.items():
            pl,ov=BK[k]
            roles=[]
            if ov is None:
                sp=spans(pl)
                multi=len(sp)>1
                assert multi==(f['cat'] is not None),(r,step,k)
                if multi:
                    for (d,o,n) in sp:
                        if d==r: roles.append(('CB',o,o+n))
                for p in pl:
                    if r in owners(p): roles.append(('KC',p))
            else:
                multi=False
                if r in owners(ov): roles.append(('KC',ov))
            assert len(roles)==len(f['copies']),(r,step,k,len(roles),len(f['copies']))
            f['roles']=list(zip(roles,f['copies']))
            f['multi']=multi
        res[step]={'push':pmap,'fl':fmap,'seg':seg}
    return res
if __name__=='__main__':
    for r in range(4):
        R=build(r)
        print('rank',r,'ok',sorted(R))
