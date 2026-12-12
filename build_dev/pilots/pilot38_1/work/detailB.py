from raceB import *
import json
Q=json.load(open('/tmp/claude-15537507/s/895465372081/scratchpad/pilot38_1/app/questions.json'))
def shfor(r,k):
    fl=reuse_flags(r,k)
    return lambda a,b: (b==a+1 and fl[a]=='yes')
for q in Q['handed_over']:
    r,k,n=q['rank'],q['step'],q['tensor']
    if k<2: continue
    print(q); 
    for x in handed(r,k,n,shfor(r,k)): print('    ',x)
for q in Q['applied']:
    k,n=q['step'],q['tensor']
    if k<2: continue
    print(q)
    for r in range(4):
        print('   rank',r,reuse_flags(r,k)[bidx(n)-1:bidx(n)+1], [x for x in handed(r,k,n,shfor(r,k))])
