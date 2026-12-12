from fc import *
import bisect
def s22_done_by(R, host_t):
    pass
for rank in range(4):
    R,P,out=info(rank)
    ops7=[r for r in R if r['type']=='op' and r['stream']==7]
    seqs7=[o['seq'] for o in ops7]
    ops22=[r for r in R if r['type']=='op' and r['stream']==22]
    seqs22=[o['seq'] for o in ops22]
    for (s,k),e in sorted(out.items()):
        if k==0: continue
        C2=e['fc2.weight.copy']; C1=e['fc1.weight.copy']
        p2=e['fc2.weight.push']; p1=e['fc1.weight.push']; pi=e['attn.in_proj_weight.push']
        # last s22 op before the fc2.weight push wait (end of flush at fc2 push) -> F_prev deferral completion
        j=bisect.bisect_left(seqs22,p2['wait']['seq'])-1
        Fprev_done=ops22[j]['t_end_us']
        # F1_k deferral: last s22 op before fc2.bias push wait
        # fc2.bias push is the push right after fc2.weight; find by seq: first push wait after C2 seq
        # simpler: s22 ops between C2 and C1: flush fc2.weight (div, copy), fc2.bias copy, flush fc2.bias (div, copy)
        a=seqs22.index(C2['seq']); b=seqs22.index(C1['seq'])
        mid=ops22[a+1:b]
        # mid: div_, copy(partition fc2.w), copy(fc2.bias push), div_, copy(partition fc2.bias)
        F1_done=mid[1]['t_end_us']
        # the cat producing in_proj grad: last cat on s7 before in_proj push record
        jj=bisect.bisect_left(seqs7,pi['rec']['seq'])
        win=[o for o in ops7[:jj] if o['seq']>p1['wait']['seq']]
        cat=[o for o in win if o['name']=='aten::cat'][-1]
        sub=cat['t_submit_us']
        st = f"cat sub={sub:.0f} [{cat['t_start_us']:.0f},{cat['t_end_us']:.0f}] Fprev_done={Fprev_done:.0f}({'Y' if Fprev_done<=sub else 'n'}) F1_done={F1_done:.0f}({'Y' if F1_done<=sub else 'n'}) C1=[{C1['t_start_us']:.0f},{C1['t_end_us']:.0f}] C1vsCat={'C1<cat' if C1['t_end_us']<=cat['t_start_us'] else ('cat<C1' if cat['t_end_us']<=C1['t_start_us'] else 'OVL')}"
        print(f"r{rank} s{s} b{k} {st}")
