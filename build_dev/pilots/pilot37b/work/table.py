import sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot37b/work')
import analyze as A
from layout import *
order=push_order()
ab={'intact':'.','corrupted':'X','unknown':'?','correct':'.','wrong':'X'}
print('tensor'.ljust(34),' '.join(f'r{r}:s2-7 ' for r in range(4)),' applied s2-7')
for t in order:
    row=[]
    for r in range(4):
        row.append(''.join(ab[A.handed(r,s,t)] for s in range(2,8)))
    ap=''.join(ab[A.applied(s,t)] for s in range(2,8))
    print(t.ljust(34),'  '.join(row),'   ',ap, ' chunk',A.chunk_of(t)+1)
