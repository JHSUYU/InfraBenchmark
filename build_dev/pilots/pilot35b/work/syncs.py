from parse import *
recs=load(0)
last_rec={}
for x in recs:
    if x['type']=='event_record': last_rec[x['event']]=x
    if x['type']=='sync_event':
        r=last_rec.get(x['event'])
        print(x['seq'], 'sync ev',x['event'],'recorded on stream',r['stream'] if r else None,'t',x['t_us'])
