import sys; sys.path.insert(0,'/tmp/claude-15537507/s/895465372081/scratchpad/pilot36a/work')
from hb import *
def pushes(recs):
    """identify push copies: s7 event_record, s22 event_wait same event, then next s22 record is op copy_"""
    res=[]
    n=len(recs)
    for i,x in enumerate(recs):
        if x['type']=='event_record' and x['stream']==7:
            # next record
            y=recs[i+1]
            if y['type']=='event_wait' and y['stream']==22 and y['event']==x['event']:
                # find next s22 op
                j=i+2
                while recs[j]['type']!='op' or recs[j]['stream']!=22: j+=1
                res.append((i,recs[j]))
    return res
