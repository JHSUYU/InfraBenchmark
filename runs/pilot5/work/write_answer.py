import sys, json
sys.path.insert(0, '.')
from layout import *
from analyze import analyze_rank
Q = json.load(open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/questions.json'))
ALL = {r: analyze_rank(r) for r in range(4)}
ho = []
for q in Q['handed_over']:
    r, s, t = q['rank'], q['step'], q['tensor']
    v = 'not_recorded' if s < 2 else ALL[r][0][(s, t)][0]
    ho.append({"rank": r, "step": s, "tensor": t, "value": v})
ap = []
notes = []
for q in Q['applied']:
    s, t = q['step'], q['tensor']
    if s < 2:
        ap.append({"step": s, "tensor": t, "value": "not_recorded"}); continue
    ins = {r: ALL[r][0][(s, t)][0] for r in range(4)}
    outs = {x[0]: ALL[x[0]][1][(s, t)][0] for x in owners(t)}
    bad_in = sorted(r for r, v in ins.items() if v == 'corrupted')
    bad_out = sorted(r for r, v in outs.items() if v == 'bad')
    unk = any(v == 'unknown' for v in ins.values()) or any(v == 'unknown' for v in outs.values())
    if bad_in or bad_out:
        e = {"step": s, "tensor": t, "value": "wrong", "bad_input_ranks": bad_in, "bad_output_ranks": bad_out}
        if unk: notes.append((s, t, ins, outs))
    elif unk:
        e = {"step": s, "tensor": t, "value": "unknown"}
    else:
        e = {"step": s, "tensor": t, "value": "correct"}
    ap.append(e)
ans = {
    "source_file": "fleetrain/runtime/shard/flat_optimizer.py",
    "function": "sync_chunk",
    "handed_over": ho,
    "applied": ap,
    "explanation": (
        "With async_grad_sync the gradient all-reduce in FleetrainShardOptimizer.sync_chunk is issued with "
        "async_op=True and its handle is only queued in pending_collectives; nothing makes the sync stream wait for it. "
        "The function returns the not-yet-reduced tensor and its users run at once on the sync stream: the copy back "
        "into the chunk buffer (sync_chunk_multi_dest) and keep_owned_grad (flush_grad_queue) can read the gradient before "
        "NCCL has averaged it, so a rank applies its own local/4 value. Also the wait_stream in sync_flat_grads no longer "
        "covers the collective, and push_grad_to_queue only waits for collectives older than 4 (_limit_pending_collectives) "
        "while there are only 2 chunk buffers, so the compute stream writes new gradients (and older in-place all-reduces write their "
        "results) into a buffer that a running or not-yet-started all-reduce still reads. Which of these races hits "
        "depends on timing, so results differ from run to run."),
}
json.dump(ans, open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot5/app/answer.json', 'w'), indent=1)
for e in ho: print(e)
for e in ap: print(e)
print('undecided-set notes', notes)
