import json
from analyze import handed_over, applied
q=json.load(open("../app/questions.json"))
mh={'ok':'intact','bad':'corrupted','unk':'unknown','not_recorded':'not_recorded'}
ma={'ok':'correct','bad':'wrong','unk':'unknown','not_recorded':'not_recorded'}
ans={"source_file":"fleetrain/runtime/shard/flat_optimizer.py","function":"flush_grad_queue","handed_over":[],"applied":[]}
for e in q['handed_over']:
    s,_=handed_over(e['rank'],e['step'],e['tensor']); ans['handed_over'].append(dict(e,value=mh[s]))
for e in q['applied']:
    s,_=applied(e['step'],e['tensor']); ans['applied'].append(dict(e,value=ma[s]))
ans["explanation"]=("With async_grad_sync + packed_grads, flush_grad_queue starts the bucket reduction on the side stream "
 "(div_, cat, nccl all_reduce, copy-back, keep_owned_grad copies) and then drops every reference to the bucket buffer "
 "(non-owned grads are dropped, owned grads re-pointed, self.grad_queue_buffers = []). There is no record_stream / wait, "
 "so the CUDA caching allocator hands the same block to the torch.empty in push_grad_to_queue for the next bucket, and the "
 "default stream copies the next gradients into memory the side stream is still dividing, reading, all-reducing in place "
 "and writing back into. (The original design kept two buffers and swapped between them.) Steps 2-7 are fully in the trace; "
 "step 1 is cut, so its entries are not_recorded.")
json.dump(ans,open("../app/answer.json","w"),indent=1)
print(json.dumps(ans,indent=1))
