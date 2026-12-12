import sim2, sim3
from sim2 import *
lay=sim3.variants['L1']
for r in range(4):
    w=sim2.run(r,lay,0)
    for k in sorted(w):
        if (r,)+k in [(2,5,4,'fc2'),(1,2,1,'fc2'),(1,2,2,'fc2'),(3,6,5,'fc2'),(1,1,3,'fc2'),(0,7,5,'fc1'),(0,2,2,'fc1'),(0,5,5,'fc1'),(1,5,5,'fc1'),(0,7,2,'fc1'),(1,7,2,'fc1'),(2,7,2,'fc1')]:
            v=w[k]; p=v['push']
            print((r,)+k,'copy',[p['t_start_us'],p['t_end_us']],'lo',v['lo'],[(h[0], None if h[1] is None else (h[1]['seq'],h[1]['t_start_us'],h[1]['t_end_us'])) for h in v['hits']])
