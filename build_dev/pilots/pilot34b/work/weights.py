import sys
from parse import *
# For each rank/step/block: find fc2 and fc1 groups and their weight push copies.
res={}
for r in range(4):
    recs=load(r); seg=segment(recs); pidx=set(pushes(recs))
    for step in range(8):
        items=[(i,d) for i,(s,p,d) in enumerate(seg) if s==step and p=='B' and d['type']=='op']
        # find gelu_backward positions
        gpos=[k for k,(i,d) in enumerate(items) if d['name']=='aten::gelu_backward']
        for bi,gk in enumerate(gpos):
            block=5-bi
            # fc2 group: last 'aten::copy_' s7 before gk, preceded by mm,mm,(sum)
            k=gk-1
            # walk back to find s7 copy_
            while not (items[k][1]['stream']==7 and items[k][1]['name']=='aten::copy_'): k-=1
            fc2_clone=items[k][1]
            k2=k-1
            while not (items[k2][1]['stream']==7 and items[k2][1]['name']=='aten::mm'): k2-=1
            fc2_mmw=items[k2][1]
            # pushes between fc2 clone and gelu (host order)
            pl=[items[j][1] for j in range(k+1,gk) if items[j][0] in pidx]
            fc2w_push=pl[0] if pl else None
            # fc1 group after gelu
            k=gk+1
            mms=[]
            while True:
                d=items[k][1]
                if d['stream']==7 and d['name']=='aten::mm': mms.append(d)
                if d['stream']==7 and d['name']=='aten::copy_': break
                k+=1
            fc1_clone=items[k][1]; fc1_mmw=mms[1]
            j=k+1; pl=[]
            while j<len(items) and items[j][1]['name']!='aten::native_layer_norm_backward':
                if items[j][0] in pidx: pl.append(items[j][1])
                j+=1
            fc1w_push=pl[0] if pl else None
            res[(r,step,block)]=dict(fc2_mmw=fc2_mmw,fc2_clone=fc2_clone,fc2w_push=fc2w_push,fc1_mmw=fc1_mmw,fc1_clone=fc1_clone,fc1w_push=fc1w_push)
import pickle
pickle.dump(res,open('weights.pkl','wb'))
def iv(d): return f"[{d['t_start_us']:.0f},{d['t_end_us']:.0f}]"
for key in sorted(res):
    v=res[key]
    print(key, 'fc2: mmw',iv(v['fc2_mmw']),'clone',iv(v['fc2_clone']),'push',iv(v['fc2w_push']),'d=%.0f'%(v['fc2w_push']['t_end_us']-v['fc2w_push']['t_start_us']),
          '| fc1: mmw',iv(v['fc1_mmw']),'clone',iv(v['fc1_clone']),'push',iv(v['fc1w_push']),'d=%.0f'%(v['fc1w_push']['t_end_us']-v['fc1w_push']['t_start_us']))
