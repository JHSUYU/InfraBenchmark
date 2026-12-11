import sys
sys.path.insert(0,"/tmp/claude-15537507/s/242905464494/scratchpad/pilot11a/work")
from analyze import *
sym={'correct':'.','wrong':'W','unknown':'?','noacc':'-'}
for r in range(4):
    so,res=get_pairs(r)
    print('rank',r)
    for n in so:
        row=''
        for m in range(18):
            st,_=status(r,m,n)
            row+=sym[st]+(' ' if m%3==2 else '')
        print(f'  {n:32s} {row}')
