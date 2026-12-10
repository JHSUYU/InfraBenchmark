"""Reference solution. Reads only files the agent can see (under /app).

usage: solve.py --rank R --step S        (the rank and step named in the task)
       solve.py --dump-all FILE          (classification of every rank/step; used
                                          by the task authors to cross-check)

Part 1 (source) is the result of reading src/deepspeed/runtime/zero/stage_1_and_2.py:

  * backward() allocates two gradient buffers, self.ipg_buffer[0] and [1], when
    overlap_comm is on, and sets self.ipg_index = 0.
  * The gradient hook of every parameter ends up in
    reduce_independent_p_g_buckets_and_remove_grads(). It copies the parameter's
    gradient into self.ipg_buffer[self.ipg_index] on the current (compute)
    stream, at the offset given by the parameters already in the bucket. When
    the next parameter would not fit it first calls reduce_ipg_grads() and then
    switches self.ipg_index to the other buffer.
  * reduce_ipg_grads() -> average_tensor() runs the averaging on
    self.reduction_stream: tensor.div_() and then an all_reduce, both IN PLACE on
    the whole bucket buffer. Before doing so it calls
        stream.wait_stream(current_stream)
    so the reduction stream waits for the compute stream. Nothing ever makes the
    compute stream wait for the reduction stream.
  * So when the hook comes back to a buffer two buckets later, the reduction of
    the previous contents of that buffer may still be queued or running. New
    gradients are then copied over data the reduction has not consumed yet, and
    a late reduction overwrites, with its result, gradients that were copied in
    for a later bucket.

Part 2 (trace):

  * The compute stream is the stream with most ops; the communication stream is
    the one that runs nccl::* ops; the reduction stream is the third stream, the
    one that is told to wait for events recorded on the compute stream.
  * Every "event_record on compute stream, event_wait of that event on the
    reduction stream" is one call of average_tensor(), i.e. one bucket hand-off.
    Hand-off number j of a training step is bucket j and uses buffer j % 2. The
    aten::div_ on the reduction stream and the nccl::all_reduce on the
    communication stream that follow it are the reduction of bucket j.
  * train.py sets reduce_bucket_size to exactly one block (weight + bias), so
    bucket j holds one block. Backward visits the blocks from last to first:
    bucket j is block n-1-j. Within a block the bias gradient is ready first
    (h @ W + b: the gradient of b is available as soon as the addition is
    differentiated, the gradient of W only after the matmul), so the first
    aten::copy_ of a bucket on the compute stream is the bias at offset 0 and
    the second the weight behind it. All buckets have the same layout.
  * For bucket j and one of the two byte ranges (bias / weight), every GPU
    operation that wrote that range of buffer j % 2 is a "writer": the copies of
    buckets j, j+-2, j+-4, ... for that range, and the reductions (div_ start to
    all_reduce end) of the other buckets on that buffer. What the reduction of
    bucket j read is decided by the times at which the GPU really ran them:
      - some writer overlaps the reduction's own window, or the last writer
        before it overlaps another writer             -> "unknown"
      - the last writer before it is the copy of bucket k -> block n-1-k
      - the last writer before it is another reduction    -> "other" (the bytes
        held an already averaged result, not a gradient of this rank)
"""
import argparse
import collections
import json
import os

APP = os.environ.get("APP_DIR", "/app")


def load(rank):
    with open(os.path.join(APP, "trace", f"rank{rank}.jsonl")) as f:
        return [json.loads(line) for line in f]


def classify(recs):
    """-> {step: {tensor name: block index | "other" | "unknown"}}"""
    ops = [r for r in recs if r["type"] == "op"]
    compute = collections.Counter(r["stream"] for r in ops).most_common(1)[0][0]
    comm = collections.Counter(r["stream"] for r in ops if r["name"].startswith("nccl::")).most_common(1)[0][0]
    recorded_on, third = {}, collections.Counter()
    for r in recs:
        if r["type"] == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif r["type"] == "event_wait" and recorded_on.get(r["event"]) == compute and r["stream"] not in (compute,
                                                                                                         comm):
            third[r["stream"]] += 1
    reduction = third.most_common(1)[0][0]

    out = {}
    recorded_on = {}
    state = {"step": None, "buckets": [], "fills": [], "active": None, "in_backward": False}

    def close_step():
        step, buckets = state["step"], state["buckets"]
        if step is None or not buckets:
            return
        n = len(buckets)
        for b in buckets:
            assert len(b["fills"]) == 2 and b["div"] is not None and b["ar"] is not None, (step, b)
        table = {}
        for j, b in enumerate(buckets):
            window = (b["div"]["t_start_us"], b["ar"]["t_end_us"])
            for part, kind in enumerate(("bias", "weight")):
                writers = []
                for k in range(j % 2, n, 2):
                    f = buckets[k]["fills"][part]
                    writers.append((f["t_start_us"], f["t_end_us"], "fill", k))
                    if k != j:
                        writers.append((buckets[k]["div"]["t_start_us"], buckets[k]["ar"]["t_end_us"], "reduction", k))
                started = [w for w in writers if w[0] < window[1]]
                value = "unknown"
                if not any(w[1] > window[0] for w in started):
                    last = max(started, key=lambda w: w[1])
                    if not any(w[1] > last[0] for w in started if w is not last):
                        value = n - 1 - last[3] if last[2] == "fill" else "other"
                table[f"blocks.{n - 1 - j}.{kind}"] = value
        out[step] = table

    for r in recs:
        t = r["type"]
        if t == "step_begin":
            close_step()
            state.update(step=r["step"], buckets=[], fills=[], active=None, in_backward=True)
        elif t == "event_record":
            recorded_on[r["event"]] = r["stream"]
        elif t == "event_wait":
            if state["in_backward"] and r["stream"] == reduction and recorded_on.get(r["event"]) == compute:
                state["active"] = {"fills": state["fills"], "div": None, "ar": None}
                state["buckets"].append(state["active"])
                state["fills"] = []
        elif t == "sync_device":
            # The library waits for the whole device once all buckets of the step are handed off.
            # (Other device-wide waits can occur before the first hand-off, e.g. from timers.)
            if state["buckets"]:
                state.update(in_backward=False, active=None)
        elif t == "op" and state["in_backward"]:
            active = state["active"]
            if r["stream"] == compute and r["name"] == "aten::copy_":
                state["fills"].append(r)
            elif active is not None and r["stream"] == reduction and r["name"] == "aten::div_" and active["div"] is None:
                active["div"] = r
            elif active is not None and r["stream"] == comm and r["name"] == "nccl::all_reduce" and active["ar"] is None:
                active["ar"] = r
    close_step()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int)
    ap.add_argument("--step", type=int)
    ap.add_argument("--dump-all")
    args = ap.parse_args()
    if args.dump_all:
        everything = {}
        rank = 0
        while os.path.exists(os.path.join(APP, "trace", f"rank{rank}.jsonl")):
            everything[rank] = classify(load(rank))
            rank += 1
        json.dump(everything, open(args.dump_all, "w"))
        return
    table = classify(load(args.rank))[args.step]
    counts = collections.Counter("own" if v == int(k.split(".")[1]) else "replaced" if isinstance(v, int) else v
                                 for k, v in table.items())
    answer = {
        "source_file": "deepspeed/runtime/zero/stage_1_and_2.py",
        "function": "average_tensor",
        "buffer": "ipg_buffer",
        "contributed": table,
        "explanation":
        ("With overlap_comm the optimizer alternates between two gradient buffers (ipg_buffer[0], ipg_buffer[1]). "
         "average_tensor() makes the reduction stream wait for the compute stream, but the compute stream never "
         "waits for the reduction stream. When reduce_independent_p_g_buckets_and_remove_grads() switches back to "
         "a buffer, the reduction of its previous contents may not have run yet. New gradients are copied over "
         "data that has not been reduced, and late reductions (div_ and all_reduce work in place) overwrite "
         "gradients of later buckets with their results. How it turns out depends on timing, hence the "
         f"run-to-run differences. For rank {args.rank}, step {args.step}: {dict(counts)}."),
    }
    with open(os.path.join(APP, "answer.json"), "w") as f:
        json.dump(answer, f, indent=1)
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
