import json
base = '/tmp/claude-15537507/s/242905464494/scratchpad/pilot8b/app/trace/'
for r in range(4):
    recs = [json.loads(l) for l in open(base + f'rank{r}.jsonl')]
    print('=== rank', r)
    line = []
    n = len(recs)
    for i, x in enumerate(recs):
        start = (x['type'] == 'event_record' and x['stream'] == 7 and i + 1 < n
                 and recs[i + 1]['type'] == 'event_wait' and recs[i + 1]['stream'] == 20)
        if (x['type'] == 'op' and x['name'] in ('aten::embedding', 'nccl::all_gather_into_tensor')) or start:
            if line:
                print('  ', ' '.join(line))
                line = []
        if x['type'] == 'op' and x['name'] == 'aten::embedding':
            print(' --forward at seq', x['seq'])
            continue
        if x['type'] == 'op' and x['name'] == 'nccl::all_gather_into_tensor':
            print(' --allgather at seq', x['seq'])
            continue
        if start:
            line = [f"F@{x['seq']}:"]
            continue
        if x['type'] == 'op' and x['stream'] in (20, 16):
            nm = x['name'].split('::')[1]
            line.append(f"{nm}({x['t_end_us']-x['t_start_us']:.0f})")
        if x['type'] == 'op' and x['stream'] == 7 and x['name'] == 'aten::copy_':
            line.append('c7')
        if x['type'] == 'sync_device':
            line.append('SYNC')
    if line:
        print('  ', ' '.join(line))
