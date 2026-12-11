# Trace format

One file per process (= per GPU = per rank): `rank<N>.jsonl`. Each line is one
JSON record; its `type` is one of the record types below. Records appear in the
order in which the recorder saw the program issue them; `seq` numbers them from
0 within a file. (A call that itself waits for the GPU can be listed just
before the wait it contains, so `t_us` / `t_submit_us` are not strictly
increasing.) `seq` values and event numbers of different files are unrelated.

All times are in microseconds since the first record of that file.
Each file has its own zero point: times of different files cannot be compared
directly.
Host-side times and GPU-side times are on the same clock.

## Record types

`op` — a framework call that did work on the GPU.

| field | meaning |
|---|---|
| `name` | operator name. `aten::*` are PyTorch operators; `nccl::*` are collective communication calls |
| `stream` | id of the CUDA stream on which the GPU work ran |
| `t_submit_us` | when the host issued the work to CUDA |
| `t_start_us`, `t_end_us` | when the GPU started and finished executing it |
| `kernels` | names of the GPU kernels / memory copies the call launched |

`event_record` — `{event, stream, t_us}`. A CUDA event was recorded on the
stream (`cudaEventRecord`). The event completes when all work issued to that
stream before this point has finished.

The same event can be recorded again later; it then stands for the later point,
and a wait refers to the most recent record before it.

`event_wait` — `{event, stream, t_us}`. The stream was told to wait for the
event (`cudaStreamWaitEvent`): work issued to this stream after this point does
not start before the event has completed. The host does not block.

`sync_stream` — `{stream, t_us}`. The host blocked until all work issued so far
to that stream had finished (`cudaStreamSynchronize`).

`sync_device` — `{t_us}`. The host blocked until all work issued so far to
every stream had finished (`cudaDeviceSynchronize`).

`sync_event` — `{event, t_us}`. The host blocked until the event had completed
(`cudaEventSynchronize`).

For the three `sync_*` records `t_us` is the time at which the host made the
call. The host stayed blocked from then until the condition was met.

## What the times of an `op` tell

Between `t_start_us` and `t_end_us` the GPU read the op's inputs and wrote its
outputs; when exactly within that interval is not recorded. If the intervals of
two ops that touch the same memory intersect, and nothing forces an order
between them, the recording does not tell which of them came first.

## What is not in the trace

- The first part of the recording. Each file has been cut off at a point in
  the middle of the run - not at the boundary of a training step, and not at
  the same point of the program for every rank. `seq` and all times count from the first
  record of the file. The files continue until the training
  loop has finished (what the script does after the last step is not recorded).
  Near the beginning of a file an `event_wait` or `sync_event` can therefore
  refer to an event whose `event_record` is in the part that was cut off.
- Any marker of where a training step begins or ends.
- Calls that did no GPU work (views, shape manipulation, CPU-only work).
- Memory addresses and source code locations.
- CUDA events that are not recorded or waited for through PyTorch's event
  objects. The `event_record` / `event_wait` records are the ones made by
  `torch.cuda.Event`, by `Stream.wait_stream` / `Stream.wait_event` and by
  PyTorch's communication backend around its collective calls. Internal
  bookkeeping of PyTorch that calls CUDA directly is not listed, so the
  absence of a record does not show that no such call was made.
- Streams and events that the communication library creates internally.
  (PyTorch issues every collective call on a dedicated CUDA stream of its own.
  That stream, the `nccl::*` ops on it and the events PyTorch records and waits
  on around them *are* in the trace.)

The recorder slows the host side of the program down. It adds no waits or
synchronisation of its own.
