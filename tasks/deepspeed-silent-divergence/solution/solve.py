"""Reference solution. Reads only files the agent can see (under /app).

Part 1 (source) is the result of reading src/deepspeed/runtime/zero/stage_1_and_2.py:

  * backward() allocates two gradient buffers, self.ipg_buffer[0] and [1], when
    overlap_comm is on, and sets self.ipg_index = 0.
  * The gradient hook of every parameter ends up in
    reduce_independent_p_g_buckets_and_remove_grads(). It copies the parameter's
    gradient into self.ipg_buffer[self.ipg_index] on the current (compute)
    stream. When the buffer is full it first calls reduce_ipg_grads() and then
    switches self.ipg_index to the other buffer.
  * reduce_ipg_grads() -> average_tensor() runs the averaging on
    self.reduction_stream. Before doing so it calls
        stream.wait_stream(current_stream)
    so the reduction stream waits for the compute stream. Nothing ever makes the
    compute stream wait for the reduction stream.
  * So when the hook comes back to a buffer two fills later, the reduction of
    the previous contents of that buffer may still be queued or running, and the
    new gradients overwrite data that the reduction has not consumed yet.

Part 2 (trace) finds a place in the recording where exactly that happened:

  * The compute stream is the stream with most ops; the communication stream is
    the one that runs nccl::* ops; the reduction stream is the third stream, the
    one that is told to wait for events recorded on the compute stream.
  * Every "event_record on compute stream, event_wait of that event on the
    reduction stream" is one call of average_tensor(), i.e. one buffer hand-off.
    Hand-off number j of a training step uses buffer j % 2.
  * aten::copy_ ops on the compute stream before hand-off j (and after hand-off
    j-1) are the gradient copies that fill the buffer for hand-off j.
  * aten::div_ on the reduction stream and nccl::all_reduce on the
    communication stream after hand-off j work on the whole buffer.
  * A pair (reduction op of hand-off j, fill copy for hand-off j+2, j+4, ...)
    uses the same buffer and nothing orders them. It actually went wrong if the
    copy started on the GPU before the reduction op had finished.
"""
import collections
import json
import os

APP = os.environ.get("APP_DIR", "/app")


def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def candidates(recs):
    ops = [r for r in recs if r["type"] == "op"]
    compute = collections.Counter(r["stream"] for r in ops).most_common(1)[0][0]
    comm = collections.Counter(r["stream"] for r in ops if r["name"].startswith("nccl::")).most_common(1)[0][0]
    recorded_on = {}
    third = collections.Counter()
    for r in recs:
        if r["type"] == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif r["type"] == "event_wait" and recorded_on.get(r["event"]) == compute and r["stream"] not in (compute,
                                                                                                         comm):
            third[r["stream"]] += 1
    if not third:
        return []
    reduction = third.most_common(1)[0][0]

    out = []
    recorded_on = {}
    handoffs, fills, active, in_backward = [], [], None, False

    def close_step():
        for j, h in enumerate(handoffs):
            for m in range(j + 2, len(handoffs), 2):
                for a in h["reduce"]:
                    for b in handoffs[m]["fills"]:
                        if b["t_start_us"] < a["t_end_us"]:
                            out.append((a, b))

    for r in recs:
        t = r["type"]
        if t == "step_begin":
            close_step()
            handoffs, fills, active, in_backward = [], [], None, True
        elif t == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif t == "event_wait":
            if in_backward and r["stream"] == reduction and recorded_on.get(r["event"]) == compute:
                active = {"fills": fills, "reduce": []}
                handoffs.append(active)
                fills = []
        elif t == "sync_device":
            # The library waits for the whole device once all hand-offs of the step are issued.
            # (Other device-wide waits can occur before the first hand-off, e.g. from timers.)
            if handoffs:
                in_backward, active = False, None
        elif t == "op" and in_backward:
            if r["stream"] == compute and r["name"] == "aten::copy_":
                fills.append(r)
            elif active is not None and ((r["stream"] == reduction and r["name"] == "aten::div_") or
                                         (r["stream"] == comm and r["name"] == "nccl::all_reduce")):
                active["reduce"].append(r)
    close_step()
    return out


def main():
    answer = None
    for rank in range(64):
        if not os.path.exists(os.path.join(APP, "trace", f"rank{rank}.jsonl")):
            break
        cands = candidates(load(rank))
        if cands:
            # Take the clearest one: the copy that started longest before the reduction op finished.
            a, b = max(cands, key=lambda p: p[0]["t_end_us"] - p[1]["t_start_us"])
            answer = {
                "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
                "function": "average_tensor",
                "buffer": "ipg_buffer",
                "trace_pair": {
                    "rank": rank,
                    "first_seq": a["seq"],
                    "second_seq": b["seq"]
                },
                "explanation":
                ("With overlap_comm the optimizer alternates between two gradient buffers "
                 "(ipg_buffer[0], ipg_buffer[1]). average_tensor() makes the reduction stream wait for the "
                 "compute stream, but the compute stream never waits for the reduction stream. When "
                 "reduce_independent_p_g_buckets_and_remove_grads() switches back to a buffer, the reduction of "
                 "its previous contents may not have finished, and the new gradients are copied over it. "
                 f"In rank {rank}, op {a['seq']} ({a['name']} on stream {a['stream']}) ran on the GPU from "
                 f"{a['t_start_us']} to {a['t_end_us']} us; op {b['seq']} ({b['name']} on stream {b['stream']}), "
                 f"issued later, wrote into the same buffer at {b['t_start_us']} us, before the first had finished."),
            }
            break
    if answer is None:
        raise SystemExit("no pair found")
    with open(os.path.join(APP, "answer.json"), "w") as f:
        json.dump(answer, f, indent=1)
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
