import json, sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot9a/work')
from model import *
from extract import extract, flush_ops

def iv(op): return (op['t_start_us'], op['t_end_us'])
def rel(a,b):
    """relation of interval a to b: 'before' if a ends before b starts, 'after', or 'overlap'"""
    if a[1] < b[0]: return 'before'
    if a[0] > b[1]: return 'after'
    return 'overlap'

DATA={}  # (r,step,k) -> info
for r in range(4):
    recs,res=extract(r)
    for step,fl in res.items():
        for k,i in fl.items():
            f=flush_ops(recs,i)
            bk=buckets[k-1]
            lay,n=layout(bk)
            sp=spans(bk)
            cat = len(sp)>1
            assert (f['cat'] is not None)==cat, (r,step,k)
            cbs=[s for s in sp if s[0]==r] if cat else []
            own=[(nm,o,c) for (nm,o,c) in lay if any(x[0]==r for x in owners(nm))]
            assert len(f['s20copies'])==len(cbs)+len(own),(r,step,k,len(f['s20copies']),len(cbs),len(own))
            f['CB']=list(zip(cbs,f['s20copies'][:len(cbs)]))
            f['KO']=list(zip(own,f['s20copies'][len(cbs):]))
            f['layout']=lay; f['n']=n; f['catb']=cat; f['index']=i
            DATA[(r,step,k)]=f
    # W ops: s7 copies of bucket k params
    for step,fl in res.items():
        for k,i in fl.items():
            # s7 copies before flush k: find event_record s7 immediately before div_
            j=i-1
            while not (recs[j]['type']=='event_record' and recs[j]['stream']==7): j-=1
            endj=j
            nparams=len(buckets[k-1])
            # previous flush end
            if (k-1) in fl:
                startj=DATA[(r,step,k-1)]['end_index']
            else:
                startj=None
            cps=[]
            jj=endj-1
            while len(cps)<nparams and jj>=0:
                d=recs[jj]
                if d['type']=='op' and d['stream']==7 and d['name']=='aten::copy_': cps.append(d)
                if startj is not None and jj<startj: break
                jj-=1
            cps=cps[::-1]
            if k==10: cps=[]
            if len(cps)==nparams and k!=10:
                DATA[(r,step,k)]['W']=list(zip(DATA[(r,step,k)]['layout'],cps))
            else:
                DATA[(r,step,k)]['W']=None
            if startj is not None and k!=10:
                # check that the first copy is after flush k-1 end
                cnt=sum(1 for q in range(startj,endj) if recs[q]['type']=='op' and recs[q]['stream']==7 and recs[q]['name']=='aten::copy_')
                assert cnt==nparams,(r,step,k,cnt,nparams)
            DATA[(r,step,k)]['endj']=endj
            DATA[(r,step,k)]['recs']=recs
