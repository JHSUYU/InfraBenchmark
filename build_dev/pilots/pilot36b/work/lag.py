import sys; sys.path.insert(0,'.')
from label import *
# for each push with copy, compute which s7 ops (issued after the push) ran before the copy started / overlapped
def analyze(r):
    recs=load(r); st=steps(recs)
    out={}
    for s,(lo,hi) in enumerate(st):
        lab=labeled(recs,lo,hi)
        for q in lab:
            if q['copy'] is None: continue
            c=recs[q['copy']]
            # s7 ops issued after the push record (in record order) whose start < copy end
            k=q['rec']+1; before=[]; overlap=[]
            while k<hi:
                x=recs[k]
                if x['type']=='op' and x['stream']==7:
                    if x['t_start_us']>c['t_end_us']: 
                        # GPU in-order on s7: later ops start later; stop
                        break
                    if x['t_end_us']<c['t_start_us']: before.append(x)
                    else: overlap.append(x)
                k+=1
            out[(s,q['name'])]=(c,before,overlap)
    return out
if __name__=='__main__':
    for r in range(4):
        A=analyze(r)
        for s in range(8):
            row=[]
            for b in range(6):
                for nm in ('fc2.weight','fc1.weight'):
                    c,bef,ov=A[(s,f'blocks.{b}.{nm}')]
                    big=[x for x in bef if x['name'] in('aten::mm','aten::copy_','aten::cat')]
                    row.append(f"{len(bef)}/{len(ov)}")
            print(r,s,' '.join(row))
