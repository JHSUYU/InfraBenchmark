from raceB import *
from hostwin import ht
def windows(r,k):
    S=steps(load(r)); bw,fl,hk,ev=analyze(S[k]); F,H=B(r,k)
    W={}
    for j in range(8):
        f=fl[j]
        last=max([f['start']['t_us']]+[ht(d) for d in f['ops']])
        hs=hk[f['hooks_before']]['t_submit_us']
        W[j+1]=(last,hs)   # malloc of X_{j+2} (0-based bucket j+1) happens in (last,hs)
    AR={j+1:F[j]['A']['t_end_us'] for j in range(9)}
    return W,AR
for (r,k) in [(1,5),(1,6),(2,2),(0,5),(1,5),(2,5),(3,5),(0,3),(1,3),(2,3),(3,3)]:
    W,AR=windows(r,k)
    # after flush 6 -> malloc X7 window W[6]; X6 malloc window W[5]
    print(f"r{r} s{k}: mallocX6 in {W[5]}, mallocX7 in {W[6]};  AR2 end {AR[2]}, AR4 end {AR[4]}, AR5 end {AR[5]}, AR6 end {AR[6]}")
    print(f"        mallocX3 in {W[2]}, mallocX4 in {W[3]}; AR2 end {AR[2]} AR3 end {AR[3]}")
