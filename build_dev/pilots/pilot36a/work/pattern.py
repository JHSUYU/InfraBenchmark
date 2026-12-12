import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *
def pattern(recs):
    """Return list of steps; each a list of tokens for s22/s26 activity in backward."""
    toks=[]
    n=len(recs)
    i=0
    pend_push=False
    while i<n:
        x=recs[i]
        if x['type']=='event_record' and x['stream']==7 and i+1<n and recs[i+1]['type']=='event_wait' and recs[i+1]['stream']==22 and recs[i+1]['event']==x['event']:
            toks.append(('PUSH',x['seq']))
            i+=2; continue
        if x['type']=='op' and x['stream'] in (22,26):
            toks.append((x['name'].split('::')[1],x['seq']))
        if x['type']=='op' and x['name']=='aten::_foreach_add_':
            toks.append(('STEP',x['seq']))
        if x['type']=='sync_stream' and x['stream']==22:
            toks.append(('SYNC22',x['seq']))
        i+=1
    return toks
