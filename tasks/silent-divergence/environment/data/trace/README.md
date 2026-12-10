# Trace format

One file per process (= per GPU = per rank): `rank<N>.jsonl`. Each line is one
JSON record. Records appear in the order in which the program issued them;
`seq` numbers them from 0 within a file. `seq` values of different files are
unrelated.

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

## What is not in the trace

- The first part of the recording. Each file has been cut off at a point in
  the middle of the run - not at the boundary of a training step, and not at
  the same point of the program for every rank. `seq` and all times count from the first
  record of the file. Records can refer to events (`event_wait`, `sync_event`)
  that were recorded before the file starts. The files continue to the end of
  the program.
- Any marker of where a training step begins or ends.
- Calls that did no GPU work (views, shape manipulation, CPU-only work).
- Memory addresses and source code locations.
- Streams and events that the communication library creates internally.
  (PyTorch issues every collective call on a dedicated CUDA stream of its own.
  That stream, the `nccl::*` ops on it and the events PyTorch records and waits
  on around them *are* in the trace.)

The recorder slows the host side of the program down. It adds no waits or
synchronisation of its own.
