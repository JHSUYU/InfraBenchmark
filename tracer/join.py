"""Join the recorder output with the PyTorch (Kineto/CUPTI) profiler output.

usage: join.py TRACE_DIR            (processes every rank found in TRACE_DIR)

For each rank it reads
    rankN.recorder.json   what was called, in host order, with memory ranges,
                          events, waits and synchronisations
    rankN.kineto.json     GPU-side kernels/memcpys with real start time,
                          duration and stream, plus the "tr#<id>" labels
and writes
    rankN.trace.json      one list in host order; every operator call that did
                          GPU work has the GPU start/end time and GPU stream

How a kernel is attributed to a call: the profiler gives each GPU activity a
correlation id that it shares with the host-side CUDA runtime call that
launched it (cudaLaunchKernel, cudaMemcpyAsync, ...). That runtime call lies
inside exactly one innermost "tr#<id>" label on the same host thread.

Nothing is guessed: activities that cannot be attributed are counted and
listed in the report, and every consistency check is printed.
"""
import collections
import glob
import json
import os
import re
import statistics
import sys

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def load_kineto(path):
    data = json.load(open(path))
    events = data["traceEvents"] if isinstance(data, dict) else data
    spans = collections.defaultdict(list)  # tid -> [(ts, end, op_id)]
    runtime = []  # (tid, ts, correlation, name)
    gpu = []  # dict
    cats = collections.Counter()
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        cats[cat] += 1
        name = e.get("name", "")
        if cat == "user_annotation" and name.startswith("tr#"):
            spans[e["tid"]].append((e["ts"], e["ts"] + e["dur"], int(name[3:])))
        elif cat in ("cuda_runtime", "cuda_driver"):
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
                "device": a.get("device"),
            })
    return spans, runtime, gpu, cats


def attribute(spans, runtime):
    """correlation id -> op id, using innermost enclosing label on the same thread."""
    corr_to_op = {}
    unattributed = collections.Counter()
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
                corr_to_op[corr] = stack[-1][2]
            else:
                unattributed[name] += 1
    return corr_to_op, unattributed


def join_rank(base):
    rec = json.load(open(base + ".recorder.json"))
    spans, runtime, gpu, cats = load_kineto(base + ".kineto.json")
    corr_to_op, unattributed_rt = attribute(spans, runtime)
    report = {"kineto_categories": dict(cats), "n_gpu_activities": len(gpu)}

    per_op = collections.defaultdict(list)
    orphan = collections.Counter()
    for g in gpu:
        op = corr_to_op.get(g["correlation"])
        if op is None:
            orphan[g["name"][:60]] += 1
        else:
            per_op[op].append(g)
    report["gpu_activities_not_attributed"] = dict(orphan)
    report["runtime_calls_outside_any_label"] = dict(unattributed_rt)

    # Host clock (time.time_ns) versus profiler clock, measured on every label.
    span_start = {op: ts for lst in spans.values() for ts, _, op in lst}
    ptr_to_cupti = collections.defaultdict(collections.Counter)
    offsets = []
    multi_stream_ops = 0
    no_gpu = collections.Counter()
    out = []
    for e in rec["entries"]:
        e = dict(e)
        if e["kind"] == "op":
            acts = sorted(per_op.get(e["id"], []), key=lambda g: g["ts"])
            if e["id"] in span_start:
                offsets.append(span_start[e["id"]] - e["host_ns"] / 1000.0)
            if acts:
                streams = {g["stream"] for g in acts}
                if len(streams) > 1:
                    multi_stream_ops += 1
                e["gpu_stream"] = acts[0]["stream"]
                e["gpu_streams_all"] = sorted(streams)
                e["gpu_start_us"] = min(g["ts"] for g in acts)
                e["gpu_end_us"] = max(g["ts"] + g["dur"] for g in acts)
                e["gpu_activities"] = [{
                    "cat": g["cat"],
                    "name": g["name"],
                    "stream": g["stream"],
                    "start_us": g["ts"],
                    "dur_us": g["dur"]
                } for g in acts]
                if not e.get("collective") and e.get("launch_stream") is not None:
                    for s in streams:
                        ptr_to_cupti[e["launch_stream"]][s] += 1
            else:
                e["gpu_activities"] = []
                if e["writes"]:
                    no_gpu[e["name"]] += 1
        out.append(e)

    report["ops_total"] = sum(1 for e in out if e["kind"] == "op")
    report["ops_with_gpu_activity"] = sum(1 for e in out if e["kind"] == "op" and e["gpu_activities"])
    report["ops_with_more_than_one_gpu_stream"] = multi_stream_ops
    report["ops_with_writes_but_no_gpu_activity"] = dict(no_gpu)
    report["stream_pointer_to_profiler_stream"] = {str(k): dict(v) for k, v in ptr_to_cupti.items()}
    if offsets:
        med = statistics.median(offsets)
        report["clock_offset_us_median"] = med
        report["clock_offset_us_spread_p1_p99"] = [
            sorted(offsets)[len(offsets) // 100] - med,
            sorted(offsets)[-1 - len(offsets) // 100] - med
        ]
        # Put host-side timestamps on the profiler clock.
        for e in out:
            e["host_us"] = e.pop("host_ns") / 1000.0 + med
            if "host_end_ns" in e:
                e["host_end_us"] = e.pop("host_end_ns") / 1000.0 + med
    json.dump({"meta": rec["meta"], "join_report": report, "entries": out}, open(base + ".trace.json", "w"))
    return report


def main():
    trace_dir = sys.argv[1]
    for path in sorted(glob.glob(os.path.join(trace_dir, "rank*.recorder.json"))):
        base = path[:-len(".recorder.json")]
        report = join_rank(base)
        print(f"== {os.path.basename(base)}")
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
