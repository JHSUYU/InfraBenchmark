from parse import load
from race import ORDER, micro_segments
from params import SIZE, owned
CH=600000
# simulate buckets
buckets=[];cur=[];n=0
for p in ORDER:
    if n+SIZE[p]>CH:
        buckets.append(cur); cur=[]; n=0
    cur.append(p); n+=SIZE[p]
buckets.append(cur)
print([len(b) for b in buckets])
bad=0
for r in range(4):
    ow={x[0] for x in owned(r)}
    recs=load(r)
    for m,seg in enumerate(micro_segments(recs)):
        # split seg into flushes by div_ on stream 20
        fl=[];cur=None
        for x in seg:
            if x['type']=='op' and x['stream']==20 and x['name']=='aten::div_':
                cur=[];fl.append(cur)
            elif cur is not None and x['type']=='op' and x['stream']==24:
                cur.append(x)
        exp_n=[len([p for p in b if p in ow]) for b in buckets]
        got_n=[len(f) for f in fl]
        acc = m%3!=0 or m==0
        if acc and got_n!=exp_n: print('MISMATCH',r,m,got_n,exp_n); bad+=1
        if not acc and any(got_n): print('unexpected',r,m,got_n); bad+=1
        if len(fl)!=len(buckets): print('nflush',r,m,len(fl)); bad+=1
        # durations vs size
        if acc:
            for b,f in zip(buckets,fl):
                ps=[p for p in b if p in ow]
                for p,x in zip(ps,f):
                    d=x['t_end_us']-x['t_start_us']
                    exp=SIZE[p]*4/1.6e3/1.0  # rough us at ~6.4GB/s
                    if not (0.4*exp-1.5 <= d <= 2.5*exp+2): print('dur?',r,m,p,SIZE[p],d); bad+=1
print('bad',bad)
