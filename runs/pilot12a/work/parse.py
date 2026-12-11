import json,sys
sys.path.insert(0,'/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/work')
from model_layout import *
TR='/tmp/claude-15537507/s/242905464494/scratchpad/pilot12a/app/trace/rank%d.jsonl'
def load(r):
    return [json.loads(l) for l in open(TR%r)]
def micro_segments(L):
    # split at event_wait on stream 22 (backward start)
    segs=[];cur=None
    for d in L:
        if d['type']=='event_wait' and d['stream']==22:
            cur=[];segs.append(cur)
        if cur is not None: cur.append(d)
    return segs
def owned_order(r):
    return [n for n in hook_order() if rank_part(n,r)]
def accum_pairs(seg):
    cps=[d for d in seg if d['type']=='op' and d['stream']==22 and d['name']=='aten::copy_']
    ads=[d for d in seg if d['type']=='op' and d['stream']==18 and d['name']=='aten::add_']
    return cps,ads
if __name__=="__main__":
    for r in range(4):
        L=load(r); segs=micro_segments(L)
        own=owned_order(r)
        print("rank",r,"segments",len(segs))
        for si,seg in enumerate(segs):
            cps,ads=accum_pairs(seg)
            step,micro=divmod(si,3)
            if si in (0,1):
                for n,c,a in zip(own,cps,ads):
                    print(f"  s{step}m{micro} {n:28s} {SIZE[n]*4:8d}B copy[{c['t_start_us']:.0f},{c['t_end_us']:.0f}] dur {c['t_end_us']-c['t_start_us']:.0f}  add[{a['t_start_us']:.0f},{a['t_end_us']:.0f}] dur {a['t_end_us']-a['t_start_us']:.0f}")
            print("  seg",si,"s%dm%d"%(step,micro),"copies",len(cps),"adds",len(ads))
