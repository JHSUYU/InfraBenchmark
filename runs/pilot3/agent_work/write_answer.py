import sys, json
sys.path.insert(0, '/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/work')
from replay import classify
from model import params
res, det, buckets = classify(0, 2)
names = [n for n, _ in params]  # named_parameters order
assert len(names) == 34 and set(names) == set(res)
ans = {
  "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
  "function": "reduce_independent_p_g_buckets_and_remove_grads",
  "buffer": "ipg_buffer",
  "handed_over": {n: res[n] for n in names},
  "explanation": (
    "With overlap_comm=True and contiguous_gradients=True, ZeRO-1/2 copies each gradient (default stream) into "
    "self.ipg_buffer[self.ipg_index] and reduces full buckets asynchronously on self.reduction_stream (average_tensor: "
    "div_ by world size, then all_reduce, in place on the buffer when the bucket is one slice). average_tensor makes the "
    "reduction stream wait for the default stream, but nothing ever makes the default stream wait for the reduction stream "
    "before reduce_independent_p_g_buckets_and_remove_grads writes the next gradients into a buffer again. In addition "
    "ipg_index is flipped after every reduction, also after extra-large params (>150000 elements) that never use the buffer, "
    "so consecutive buckets often land in the SAME buffer. When the reduction stream lags (it is serialized behind "
    "all_reduces that wait for slower ranks), new gradients overwrite data not yet reduced, and late div_/in-place "
    "all_reduce/copy-back of an old bucket modify gradients of a newer bucket. Timing depends on the other ranks, so "
    "results differ run to run. Rank 0, step 2: buffer use A0 B1 C0 D1 E(xl) F1 G(xl) H1 I0 J(xl) K0 L(xl) M0. "
    "F (blocks.3.fc1.bias) was overwritten by copies 564/568/569 before its div_ 544; F's div_ 544 and in-place all_reduce 547 "
    "then hit H's blocks.2.gamma, fc2.bias, fc2.weight[0:256); I's blocks.2.fc1.weight[0:41600) was overwritten by copies "
    "624/648/652/653 before I's div_ 596/cat 597; K's blocks.1.fc1.bias was divided by 596 and overwritten by 648/652; "
    "M's blocks.0.gamma/fc2.bias/fc2.weight were divided by I's div_ 596 (gamma, fc2.bias also by K's div_ 627 and all_reduce 630), "
    "and blocks.0.fc1.weight[40192:40512) was overwritten by I's copy-back 604 of the averaged blocks.1.gamma. "
    "All conflicting accesses are >=2.6 ms apart, so no tensor is undecided.")
}
json.dump(ans, open('/tmp/claude-15537507/s/242905464494/scratchpad/pilot3/app/answer.json', 'w'), indent=2)
from collections import Counter
print(Counter(ans["handed_over"].values()))
