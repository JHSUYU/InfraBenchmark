# Training results silently change when communication overlap is enabled

A team trains a small residual MLP on 4 GPUs with DeepSpeed (ZeRO stage 1), one
process per GPU. The training script is `src/train.py`, the model is
`src/model.py`.

## Symptom

With `"overlap_comm": false` the run is reproducible bit for bit. With
`"overlap_comm": true` — an option that is only supposed to change *when*
gradient communication is scheduled, not *what* is computed — the loss curve and
the final weights differ from the reference run, and they also differ between
repeated runs of the identical command. Nothing crashes. No error or warning is
printed.

## What you have

Everything is under `/app`:

- `logs/reference.log` — rank-0 training log with `overlap_comm=false`.
- `logs/suspect.log` — rank-0 training log with `overlap_comm=true`.
- `trace/rank0.jsonl` … `trace/rank3.jsonl` — GPU activity trace of the suspect
  run (the very run that produced `logs/suspect.log`), one file per process.
  After the wrong results were noticed, the suspect configuration was re-run
  once on real hardware (4× RTX 2080 Ti) with a recorder attached; this is that
  recording. The format is described in `trace/README.md`.
- `src/deepspeed/` — the Python source of the DeepSpeed library as installed for
  these runs. `src/train.py` and `src/model.py` are the scripts that were run
  (the lines that attach the recorder have been removed).

There is no GPU here and the training cannot be re-run.

## Your job

1. Find the root cause in the library source.
2. Point to one pair of GPU operations in the trace that shows the fault
   actually happening in the recorded run: two `op` records from the same rank
   whose execution on the GPU went wrong in the way your root cause predicts.
   It is not enough that the two operations *could* go wrong; the recorded
   times must show that, in this run, they did.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example deepspeed/runtime/engine.py",
  "function": "name of the function or method that contains the faulty logic",
  "buffer": "name of the attribute that holds the data that gets corrupted",
  "trace_pair": {"rank": 0, "first_seq": 0, "second_seq": 0},
  "explanation": "a few sentences; free text, not graded"
}
```

`first_seq` and `second_seq` are the `seq` values of the two `op` records in
`trace/rank<rank>.jsonl`; their order does not matter.

The answer is accepted only if the source location (`source_file`, `function`,
`buffer`) and the trace pair are all correct.
