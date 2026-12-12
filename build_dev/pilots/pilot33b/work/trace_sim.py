from alloc_sim import *
import sys
rank=int(sys.argv[1]); step=int(sys.argv[2]); lay=sys.argv[3]
from run_sim import L
R,P,ev=build_events(rank)
A=Alloc(L[lay])
curF='F0'; fc=0
live={'F0':(A.where['F0'],X)}
def show():
    out=[]
    for seg in A.segs:
        base=seg[0][0]
        out.append(' | '.join(f"{(b[0]-base)/X:5.2f}:{b[1]/X:4.2f}{'' if b[2]=='alloc' else ('P' if b[2]=='pend' else 'F')}:{b[3] or ''}" for b in seg))
    return '\n      '.join(out)
for (t,o,kind,args) in ev:
    tag=None
    if kind=='alloc':
        nm,size,op=args; a=A.malloc(nm,size,t); live[nm]=(a[0],a[1]); tag=f"alloc {nm} @{a[0]}"
    elif kind=='free':
        nm=args[0]; A.free(nm,t); live.pop(nm); tag=f"free {nm}"
    elif kind=='defer':
        nm,c=args; A.defer(nm,c); live.pop(nm); tag=f"defer {nm} until {c:.0f}"
    elif kind=='realloc':
        c=args[0]; fc+=1; nf=f'F{fc}'; a=A.malloc(nf,X,t); live[nf]=(a[0],a[1]); A.defer(curF,c); live.pop(curF); tag=f"realloc {nf} @{a[0]}, defer {curF} until {c:.0f}"; curF=nf
    if tag and (f's{step}.' in tag or (kind=='realloc' and abs(t- [e for e in ev if e[3] and isinstance(e[3][0],str) and e[3][0].startswith(f's{step}.')][0][0])<3e6 and t>=[e for e in ev if e[3] and isinstance(e[3][0],str) and e[3][0].startswith(f's{step}.')][0][0])):
        print(f"t={t:.0f} {tag}\n      {show()}")
