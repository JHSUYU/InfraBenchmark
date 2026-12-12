from parse import *
import sys
def s7ops(R):
    return [r for r in R if r['type']=='op' and r['stream']==7]
for rank in range(4):
    R,P,S=parse(rank)
    ops7=s7ops(R)
    for s in range(8):
        ps=[p for p in P if p['step']==s]
        for i,p in enumerate(ps):
            c=p['copy']
            if c is None: continue
            later=[o for o in ops7 if o['seq']>p['wait']['seq'] and o['t_start_us']<c['t_end_us']]
            if later:
                before=[o for o in later if o['t_end_us']<=c['t_start_us']]
                print(f"r{rank} s{s} {NAMES[i]:32s} copy[{c['t_start_us']:.0f},{c['t_end_us']:.0f}] n_later={len(later)} n_fully_before={len(before)} :: "+' '.join(f"{o['seq']}:{o['name'][6:]}[{o['t_start_us']:.0f},{o['t_end_us']:.0f}]" for o in later[:6]))
