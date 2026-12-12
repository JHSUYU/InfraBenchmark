from fc import *
import bisect
for rank in range(4):
    R,P,out=info(rank)
    ops7=[r for r in R if r['type']=='op' and r['stream']==7]
    seqs7=[o['seq'] for o in ops7]
    for (s,k),e in sorted(out.items()):
        C1=e['fc1.weight.copy']; push=e['fc1.weight.push']
        ipush=e['attn.in_proj_weight.push']
        # s7 ops between fc1 push and in_proj push (these include ln2 bwd, MHA bwd, cat)
        a=bisect.bisect_right(seqs7,push['wait']['seq']); b=bisect.bisect_left(seqs7,ipush['rec']['seq'])
        win=ops7[a:b]
        cats=[o for o in win if o['name']=='aten::cat']
        before=[o for o in win if o['t_start_us']<C1['t_end_us']]
        status='C1 before all' if not before else ('some before' )
        cat=cats[-1] if cats else None
        rel = 'C1<cat' if cat and C1['t_end_us']<=cat['t_start_us'] else ('cat<C1' if cat and cat['t_end_us']<=C1['t_start_us'] else 'OVL')
        print(f"r{rank} s{s} b{k} {rel} nwin={len(win)} n_before_C1={len(before)}")
