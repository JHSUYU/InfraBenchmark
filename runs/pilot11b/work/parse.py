import json, sys
BASE='/tmp/claude-15537507/s/242905464494/scratchpad/pilot11b/app/trace/'
def load(r):
    return [json.loads(l) for l in open(BASE+f'rank{r}.jsonl')]
def segments(recs):
    # split into micro-batches at event_wait on stream 24 (backward start)
    idx=[i for i,r in enumerate(recs) if r['type']=='event_wait' and r['stream']==24]
    return idx
if __name__=='__main__':
    for r in range(4):
        recs=load(r)
        idx=segments(recs)
        print(r, len(idx), idx[:5])
        # event_wait on stream 24 total
        print(' waits by stream', {s:sum(1 for x in recs if x['type']=='event_wait' and x['stream']==s) for s in (7,16,20,24)})
        print(' records by stream', {s:sum(1 for x in recs if x['type']=='event_record' and x['stream']==s) for s in (7,16,20,24)})
        print(' sync types', {t:sum(1 for x in recs if x['type']==t) for t in ('sync_stream','sync_device','sync_event')})
        print(' sync_stream streams', {s:sum(1 for x in recs if x['type']=='sync_stream' and x['stream']==s) for s in (7,16,20,24)})
