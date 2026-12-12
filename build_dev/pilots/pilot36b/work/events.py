import sys; sys.path.insert(0,'.')
from label import load, steps, labeled
EPS=0.01
def flushes(recs, lo, hi):
    """return list of flush dicts: start idx (first s22 op), end idx (s22 event_record), ops"""
    out=[]; s26ev=set(); cur=None; inpart=False
    i=lo
    while i<hi:
        x=recs[i]
        if x['type']=='op' and x['stream']==22 and x['name'] in ('aten::cat','aten::div_') and cur is None:
            cur=dict(start=i, ops=[i]); inpart=False
        elif x['type']=='op' and x['stream']==22 and cur is not None:
            cur['ops'].append(i)
        elif x['type']=='op' and x['stream']==26 and cur is not None:
            cur['rs']=i
        elif x['type']=='event_record' and x['stream']==26:
            s26ev.add(x['event'])
        elif x['type']=='event_wait' and x['stream']==22 and x['event'] in s26ev and cur is not None:
            inpart=True
        elif x['type']=='event_record' and x['stream']==22 and inpart and cur is not None:
            cur['end']=i; out.append(cur); cur=None; inpart=False
        i+=1
    return out

def step_events(recs, lo, hi):
    lab=labeled(recs,lo,hi)
    fl=flushes(recs,lo,hi)
    # assign pushes to flushes
    for f in fl: f['params']=[]
    fi=0
    for q in lab:
        while fi<len(fl) and fl[fi]['start']<q['rec']: fi+=1
        if fi<len(fl): fl[fi]['params'].append(q)
    return lab, fl

if __name__=='__main__':
    r=int(sys.argv[1]); s=int(sys.argv[2])
    recs=load(r); lo,hi=steps(recs)[s]
    lab,fl=step_events(recs,lo,hi)
    for f in fl:
        print(recs[f['start']]['seq'], recs[f['end']]['seq'], [q['name'] for q in f['params']])
