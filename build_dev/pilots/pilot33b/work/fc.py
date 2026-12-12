from parse import *
import bisect
def info(rank):
    R,P,S=parse(rank)
    ops7=[r for r in R if r['type']=='op' and r['stream']==7]
    seqs7=[o['seq'] for o in ops7]
    out={}
    for s in range(8):
        ps=[p for p in P if p['step']==s]
        d={}
        for i,p in enumerate(ps):
            d[NAMES[i]]=p
        for k in range(6):
            b=f'blocks.{k}.'
            e={}
            for nm in ['fc2.weight','fc1.weight','attn.in_proj_weight']:
                p=d[b+nm]
                j=bisect.bisect_left(seqs7,p['rec']['seq'])-1   # last s7 op before record
                e[nm+'.prod']=ops7[j-1] if nm!='attn.in_proj_weight' else ops7[j-1]
                e[nm+'.copy']=p['copy']
                e[nm+'.push']=p
            out[(s,k)]=e
    return R,P,out
def fmt(o):
    if o is None: return 'None'
    return f"#{o['seq']} {o['name'][6:]} sub={o['t_submit_us']:.0f} [{o['t_start_us']:.0f},{o['t_end_us']:.0f}]"
if __name__=='__main__':
    for rank in range(4):
        R,P,out=info(rank)
        for s in range(8):
            for k in range(5,-1,-1):
                e=out[(s,k)]
                C2=e['fc2.weight.copy'];W1=e['fc1.weight.prod'];C1=e['fc1.weight.copy']
                rel2 = 'C2<W1' if C2['t_end_us']<=W1['t_start_us'] else ('W1<C2' if W1['t_end_us']<=C2['t_start_us'] else 'OVERLAP')
                nxt = out.get((s,k-1))
                if nxt:
                    W2n=nxt['fc2.weight.prod']
                    rel1 = 'C1<W2n' if C1['t_end_us']<=W2n['t_start_us'] else ('W2n<C1' if W2n['t_end_us']<=C1['t_start_us'] else 'OVERLAP')
                else: rel1='-'
                print(f"r{rank} s{s} b{k} fc2:{rel2:8s} C2[{C2['t_start_us']:.0f},{C2['t_end_us']:.0f}] W1{W1['name'][6:]}[{W1['t_start_us']:.0f},{W1['t_end_us']:.0f}] | fc1:{rel1:8s} C1[{C1['t_start_us']:.0f},{C1['t_end_us']:.0f}]")
