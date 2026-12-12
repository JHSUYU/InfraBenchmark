"""Join the recorder output with the PyTorch (Kineto/CUPTI) profiler output.

usage: join.py TRACE_DIR            (processes every rank found in TRACE_DIR)

For each rank it reads
    rankN.recorder.json   what was called, in host order, with buffer ranges,
                          events, waits and synchronisations
    rankN.kineto.json     GPU-side kernels/memcpys with real start time,
                          duration and stream, plus the "tr#<id>" labels
and writes
    rankN.trace.json      the internal trace: records in submission order

Record types in the internal trace (all times in microseconds since the first
record, on the profiler clock, which is the same clock as the host clock):
    op            a call that did GPU work: name, stream, t_submit_us (host
                  called CUDA), t_start_us / t_end_us (GPU executed), kernels,
                  reads / writes as [memory region, byte offset, byte length]
                  (internal only; a region is a set of buffers whose memory
                  overlapped at some time, see recorder.save), where (internal only)
    event_record  event E now marks the work submitted so far to stream S
    event_wait    work submitted to stream S from now on runs after event E
    sync_stream   host waited until stream S was idle
    sync_device   host waited until every stream was idle
    sync_event    host waited for event E
    step_begin    marker written by the training loop

How a kernel is attributed to a call: the profiler gives each GPU activity a
correlation id that it shares with the host-side CUDA runtime call that
launched it. That runtime call lies inside exactly one innermost "tr#<id>"
label on the same host thread.

Two documented special cases, both checked rather than assumed:
  * torch.tensor(data, device="cuda") does not notify the recorder while it
    builds the tensor; PyTorch only reports the following aten::lift_fresh.
    GPU activity outside any label is attributed to the next recorded call on
    that thread only if that call is aten::lift_fresh. Anything else is
    reported as unattributed.
  * An NCCL collective is submitted to NCCL's own stream after PyTorch made
    that stream wait for the caller's stream, and before PyTorch records the
    "finished" event on NCCL's stream. The wrapper logs the call before any of
    that happens, so the op record is moved to that exact place.

Nothing is guessed: every consistency check is printed in the report.
"""
import collections
import glob
import json
import os
import statistics
import sys

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
SYNC_KINDS = {"event_record", "event_wait", "sync_stream", "sync_device", "sync_event", "step_begin"}


def load_kineto(path):
    data = json.load(open(path))
    events = data["traceEvents"] if isinstance(data, dict) else data
    spans = collections.defaultdict(list)  # tid -> [(ts, end, op_id)]
    runtime = []  # (tid, ts, correlation, name)
    gpu = []
    cats = collections.Counter()
    rt_names = collections.Counter()
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        cats[cat] += 1
        name = e.get("name", "")
        if cat == "user_annotation" and name.startswith("tr#"):
            spans[e["tid"]].append((e["ts"], e["ts"] + e["dur"], int(name[3:])))
        elif cat in ("cuda_runtime", "cuda_driver"):
            rt_names[name] += 1
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                runtime.append((e["tid"], e["ts"], corr, name))
        elif cat in GPU_CATS:
            a = e.get("args", {})
            gpu.append({
                "cat": cat,
                "name": name,
                "ts": e["ts"],
                "dur": e["dur"],
                "stream": a.get("stream"),
                "correlation": a.get("correlation"),
            })
    return spans, runtime, gpu, cats, rt_names


def attribute(spans, runtime, op_names):
    """correlation id -> (op id, host ts of the launching call)."""
    corr_to_op = {}
    via_lift_fresh = 0
    by_tid = collections.defaultdict(list)
    for tid, ts, corr, name in runtime:
        by_tid[tid].append((ts, corr, name))
    for tid, calls in by_tid.items():
        sp = sorted(spans.get(tid, []))
        calls.sort()
        stack = []
        i = 0
        for ts, corr, name in calls:
            while i < len(sp) and sp[i][0] <= ts:
                while stack and stack[-1][1] <= sp[i][0]:
                    stack.pop()
                stack.append(sp[i])
                i += 1
            while stack and stack[-1][1] < ts:
                stack.pop()
            if stack:
                corr_to_op[corr] = (stack[-1][2], ts)
            elif i < len(sp) and op_names.get(sp[i][2]) == "aten::lift_fresh":
                corr_to_op[corr] = (sp[i][2], ts)
                via_lift_fresh += 1
    return corr_to_op, via_lift_fresh


def join_rank(base):
    rec = json.load(open(base + ".recorder.json"))
    entries = rec["entries"]
    region = rec["buf_region"]  # buffer serial -> [region, offset of the buffer inside the region]

    def place(x):
        """[buffer serial, offset, length, ...] -> [region, offset in region, length]. Buffers that
        occupied the same memory (at different times) thereby get comparable coordinates."""
        rid, shift = region[str(x[0])]
        return [rid, shift + x[1], x[2]]

    spans, runtime, gpu, cats, rt_names = load_kineto(base + ".kineto.json")
    op_names = {e["id"]: e["name"] for e in entries if e["kind"] == "op"}
    corr_to_op, via_lift_fresh = attribute(spans, runtime, op_names)
    rep = {"profiler_categories": dict(cats), "gpu_activities": len(gpu)}

    per_op = collections.defaultdict(list)
    orphan = collections.Counter()
    for g in gpu:
        hit = corr_to_op.get(g["correlation"])
        if hit is None:
            orphan[g["name"][:60]] += 1
        else:
            g["submit"] = hit[1]
            per_op[hit[0]].append(g)
    rep["gpu_activities_not_attributed"] = dict(orphan)
    rep["gpu_activities_attributed_via_lift_fresh"] = via_lift_fresh

    # ---- clock check: label start (profiler clock) minus host time taken just before
    span_start = {op: ts for lst in spans.values() for ts, _, op in lst}
    offs = sorted(span_start[e["id"]] - e["host_us"] for e in entries if e["kind"] == "op" and e["id"] in span_start)
    if offs:
        rep["label_start_minus_host_time_us"] = {
            "min": round(offs[0], 1),
            "median": round(statistics.median(offs), 1),
            "p99": round(offs[-1 - len(offs) // 100], 1)
        }

    # ---- move each collective to where it is really submitted to NCCL's stream
    order = list(range(len(entries)))
    nccl_serial_of = {}
    anomalies = collections.Counter()
    pos_of = {id(e): i for i, e in enumerate(entries)}
    moves = {}  # entry index -> index it must precede
    for i, e in enumerate(entries):
        if e["kind"] != "op" or not e.get("collective") or not per_op.get(e["id"]):
            continue
        end = e.get("host_end_us", float("inf"))
        nccl, target = None, None
        for j in range(i + 1, len(entries)):
            x = entries[j]
            if x["host_us"] > end:
                break
            if x["tid"] != e["tid"]:
                continue
            if nccl is None and x["kind"] == "event_wait" and x["stream"] != e["launch_stream"]:
                nccl = x["stream"]
            elif nccl is not None and x["kind"] == "event_record" and x["stream"] == nccl:
                target = j
                break
        if target is None:
            anomalies["collective_without_expected_event_pattern"] += 1
            continue
        nccl_serial_of[e["id"]] = nccl
        moves[i] = target
    if moves:
        before = collections.defaultdict(list)
        for i, t in moves.items():
            before[t].append(i)
        order = []
        for i in range(len(entries)):
            for m in before.get(i, ()):
                order.append(m)
            if i not in moves:
                order.append(i)
    rep["collectives_repositioned"] = len(moves)

    # ---- stream serial -> profiler stream id
    serial_to_prof = collections.defaultdict(collections.Counter)
    multi_stream_ops = 0
    for e in entries:
        if e["kind"] != "op":
            continue
        acts = per_op.get(e["id"])
        if not acts:
            continue
        streams = {g["stream"] for g in acts}
        if len(streams) > 1:
            multi_stream_ops += 1
        serial = nccl_serial_of.get(e["id"]) if e.get("collective") else e["launch_stream"]
        if serial is not None:
            for s in streams:
                serial_to_prof[serial][s] += 1
    rep["ops_whose_kernels_ran_on_more_than_one_stream"] = multi_stream_ops
    rep["stream_serial_to_profiler_stream_counts"] = {str(k): dict(v) for k, v in sorted(serial_to_prof.items())}
    smap = {}
    for serial, c in serial_to_prof.items():
        if len(c) != 1:
            anomalies["stream_serial_maps_to_several_profiler_streams"] += 1
        smap[serial] = c.most_common(1)[0][0]
    if len(set(smap.values())) != len(smap):
        anomalies["two_stream_serials_map_to_one_profiler_stream"] += 1

    def prof_stream(serial):
        if serial is None:
            return None
        return smap.get(serial, 1000 + serial)  # stream that never ran a kernel in this recording

    # ---- build records
    t0 = None
    records = []
    dropped = collections.Counter()
    dropped_with_writes = collections.Counter()
    recording = False
    for i in order:
        e = entries[i]
        k = e["kind"]
        if k == "recording_start":
            recording = True
            continue
        if k == "recording_stop":
            recording = False
            continue
        if not recording:
            continue
        if k == "op":
            acts = sorted(per_op.get(e["id"], []), key=lambda g: g["ts"])
            if not acts:
                dropped[e["name"]] += 1
                if e["writes"]:
                    dropped_with_writes[e["name"]] += 1
                continue
            r = {
                "type": "op",
                "name": e["name"],
                "stream": acts[0]["stream"],
                "t_submit_us": min(g["submit"] for g in acts),
                "t_start_us": min(g["ts"] for g in acts),
                "t_end_us": max(g["ts"] + g["dur"] for g in acts),
                "kernels": [g["name"].split("(")[0].split("<")[0].strip()[:80] for g in acts],
                "step": e["step"],
                "reads": [place(x) for x in e["reads"]],
                "writes": [place(x) for x in e["writes"]],
                "inexact_ranges": any(not x[3] for x in e["reads"] + e["writes"]),
                "where": e["where"],
            }
            for key in ("fill_param", "bucket_params", "op_param", "micro"):  # internal only
                if key in e:
                    r[key] = e[key]
        elif k in SYNC_KINDS:
            r = {"type": k, "t_us": e["host_us"], "step": e["step"]}
            if "micro" in e:
                r["micro"] = e["micro"]
            if "event" in e:
                r["event"] = e["event"]
            if "stream" in e:
                r["stream"] = prof_stream(e["stream"])
            if "pool_param" in e:  # internal only (task 2): the event of a kept gathered buffer
                r["pool_param"] = e["pool_param"]
                r["pool_range"] = place(e["pool_range"]) if e.get("pool_range") else None
        elif k in ("saved", "unsaved"):  # internal only: autograd saved a tensor / took it out again
            r = {"type": k, "t_us": e["host_us"], "step": e["step"], "tag": e["tag"], "param": e["param"],
                 "range": place(e["range"]) if e.get("range") else None, "tid": e["tid"]}
        elif k == "pool_take":  # internal only (task 2): a look into the kept-buffer pool (repro/z3/train.py)
            r = {"type": k, "t_us": e["host_us"], "step": e["step"], "numel": e["numel"],
                 "looked": [dict(x, range=place(x["range"])) for x in e["looked"]],
                 "got": place(e["got"]) if e.get("got") else None}
        elif k == "pool_put":  # internal only (task 2 version 8): a kept buffer put back on the pool
            r = {"type": k, "t_us": e["host_us"], "step": e["step"], "range": place(e["range"]),
                 "event": e["event"]}
        else:
            continue  # alloc/free/event_create/event_delete/stream_create: not needed downstream
        records.append(r)

    t0 = min(min(r.get("t_us", float("inf")), r.get("t_submit_us", float("inf"))) for r in records)
    for seq, r in enumerate(records):
        r["seq"] = seq
        for key in ("t_us", "t_submit_us", "t_start_us", "t_end_us"):
            if key in r:
                r[key] = round(r[key] - t0, 1)

    # Count recorder callbacks only while the profiler was running, so the two can be compared.
    kinds = collections.Counter()
    on = False
    for e in entries:
        if e["kind"] == "recording_start":
            on = True
        elif e["kind"] == "recording_stop":
            on = False
        elif on:
            kinds[e["kind"]] += 1
    rep["recorder_counts_while_recording"] = {k: kinds[k] for k in sorted(kinds) if k != "op"}
    rep["profiler_runtime_counts"] = {
        k: rt_names[k]
        for k in ("cudaEventRecord", "cudaStreamWaitEvent", "cudaStreamSynchronize", "cudaDeviceSynchronize",
                  "cudaEventSynchronize", "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaMemcpyAsync",
                  "cudaMemsetAsync")
    }
    n_coll = sum(1 for e in entries if e["kind"] == "op" and e.get("collective") and per_op.get(e["id"]))
    rep["collectives_with_gpu_activity"] = n_coll
    rep["waits_check"] = {
        "profiler_cudaStreamWaitEvent": rt_names["cudaStreamWaitEvent"],
        "recorder_event_wait": kinds["event_wait"],
        "difference": rt_names["cudaStreamWaitEvent"] - kinds["event_wait"],
        "difference_per_collective": (rt_names["cudaStreamWaitEvent"] - kinds["event_wait"]) / n_coll if n_coll else None,
    }
    rep["sync_stream_check"] = {
        "profiler_cudaStreamSynchronize": rt_names["cudaStreamSynchronize"],
        "recorder_sync_stream": kinds["sync_stream"],
        "profiler_cudaDeviceSynchronize": rt_names["cudaDeviceSynchronize"],
        "recorder_sync_device": kinds["sync_device"],
    }
    rep["ops_recorded"] = sum(1 for e in entries if e["kind"] == "op")
    rep["ops_with_gpu_activity"] = sum(1 for r in records if r["type"] == "op")
    rep["ops_dropped_no_gpu_activity_but_listed_writes"] = dict(dropped_with_writes)
    rep["ops_with_inexact_ranges"] = sum(1 for r in records if r["type"] == "op" and r["inexact_ranges"])
    rep["streams_seen"] = sorted({r["stream"] for r in records if r.get("stream") is not None})
    rep["anomalies"] = dict(anomalies)

    out = {
        "meta": rec["meta"],
        "named_ranges": sorted([region[str(b)][0], region[str(b)][1], name]
                               for b, name in rec.get("buf_names", {}).items() if str(b) in region),
        "join_report": rep,
        "records": records,
    }
    json.dump(out, open(base + ".trace.json", "w"))
    return rep


def main():
    trace_dir = sys.argv[1]
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.recorder.json"))):
        base = path[:-len(".recorder.json")]
        rep = join_rank(base)
        print(f"== {os.path.basename(base)}")
        print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
