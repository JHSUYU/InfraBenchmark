import sys; sys.path.insert(0,'.')
from run import run
import collections
v=sys.argv[1]
for r in range(4):
    res=run(r,v)
    for s in range(8):
        row=[]
        for b in range(5,-1,-1):
            for k in ('fc2','fc1'):
                st,h=res[(r,s,f'blocks.{b}.{k}.weight')]
                row.append({'correct':'.','wrong':'W','unknown':'?'}[st]+(h[0][0].split('_',1)[1][:4] if h else '    '))
        print(r,s,' '.join(row))
