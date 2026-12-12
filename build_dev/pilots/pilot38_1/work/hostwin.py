from model import *
from parse import *
# For each rank/step/flush j: host window of malloc of X_{j+1}: (last host time of flush j records, submit of first hook after flush j)
def flush_records(r,k):
    S=steps(load(r)); bw,fl,hk,ev=analyze(S[k])
    return bw,fl,hk
def ht(d):
    return d.get('t_us', d.get('t_submit_us'))
for r in range(4):
    for k in range(2,8):
        bw,fl,hk=flush_records(r,k)
        F,H=build(r,k)
        line=[]
        for j in range(9):
            f=fl[j]
            # host records of this flush: start record + ops list (with event recs)
            last=max([f['start']['t_us']]+[ht(d) for d in f['ops']])
            nxt = hk[f['hooks_before']] if j<8 else None
            ar=F[j]['A']['t_end_us']
            multi=F[j]['multi']
            if nxt is None: line.append(f"{j+1}:{'M' if multi else 'S'}:--"); continue
            hs=nxt['t_submit_us']
            if ar<last: st='done'
            elif ar>hs: st='pend'
            else: st='AMBIG'
            line.append(f"{j+1}:{'M' if multi else 'S'}:{st}")
        print(r,k,' '.join(line))
