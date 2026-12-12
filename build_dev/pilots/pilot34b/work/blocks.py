import sys
from parse import *
r=int(sys.argv[1])
recs=load(r)
seg=segment(recs)
push_idx=set(pushes(recs))
# walk backward phases
for step in range(8):
    items=[(i,d) for i,(s,p,d) in enumerate(seg) if s==step and p=='B']
    gelu_count=0
    lines=[]
    for i,d in items:
        if d['type']!='op': continue
        if d['stream']==7:
            if d['name']=='aten::gelu_backward': gelu_count+=1; lines.append(f"  --- gelu_bwd block {6-gelu_count} [{d['t_start_us']:.0f},{d['t_end_us']:.0f}]")
            if d['name'] in ('aten::mm','aten::copy_','aten::cat','aten::native_layer_norm_backward'):
                lines.append(f"  s7  {d['seq']:6d} {d['name']:<28} [{d['t_start_us']:.0f},{d['t_end_us']:.0f}] dur={d['t_end_us']-d['t_start_us']:.0f}")
        elif d['stream']==22 and i in push_idx:
            lines.append(f"      PUSH {d['seq']:6d} {d['name']:<24} sub={d['t_submit_us']:.0f} [{d['t_start_us']:.0f},{d['t_end_us']:.0f}] dur={d['t_end_us']-d['t_start_us']:.0f}")
    print(f"=== rank {r} step {step}")
    print("\n".join(lines[:int(sys.argv[2]) if len(sys.argv)>2 else 10**6]))
