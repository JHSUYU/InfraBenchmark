# Training on 4 GPUs gives different results every time

A team trains a small Transformer language model on 4 GPUs with its
distributed-training library DeepSpeed, one process (rank) per GPU. The
training script is `src/train.py`, the model is `src/model.py`.

## Symptom

All random seeds are fixed, every run sees exactly the same data, and
`torch.use_deterministic_algorithms(True)` is set. Nevertheless two runs of
the identical command on the same machine produce different loss curves and
different final weights. Nothing crashes. No error or warning is printed.

## What you have

Everything is under `/app`:

- `logs/run_a.log`, `logs/run_b.log` — rank-0 training logs of two runs of the
  identical command.
- `trace/rank0.jsonl` … `trace/rank3.jsonl` — GPU activity trace of run B, one
  file per rank. Run B was executed on real hardware (4× RTX 2080 Ti) with a
  recorder attached; run A was executed without it. The files do not cover
  the whole run: the first part of the recording has been cut off, so they
  start somewhere in the middle of the run and continue to the end of the
  program. The format is described in `trace/README.md`.
- `src/deepspeed/` — the Python source of the library. `src/train.py` and
  `src/model.py` are the scripts that were run (the lines that attach the
  recorder have been removed).

There is no GPU here and the training cannot be re-run.

## Your job

1. Find the root cause in the library source.
2. Work out what it did in the recorded run. Do this for **every training
   step that is completely contained in the trace files of all four ranks**
   (steps are numbered from 0, as in the logs).

   In every step each rank computes a gradient for each of the model's
   @NTENSORS@ parameter tensors (names as in `model.named_parameters()`, for
   example `blocks.2.fc1.weight`) and hands it over to be averaged with the
   gradients of the other ranks. The averaged gradient is then applied to the
   weights.

   **(a) `handed_over`** — for every rank, every such step and every tensor:
   what the rank actually handed over for that tensor.

   - `"intact"` — every element was what a correct run would hand over: the
     value this rank computed in this step for exactly that element, prepared
     for averaging exactly as intended;
   - `"corrupted"` — at least one element was definitely something else;
   - `"unknown"` — neither of the two can be established: no element is
     definitely wrong, but for at least one element the recorded times do not
     decide it.

   **(b) `applied`** — for every such step and every tensor: the averaged
   gradient that was finally applied to the tensor.

   - `"correct"` — every element was the average, over the four ranks, of the
     values the ranks computed in this step for exactly that element;
   - `"wrong"` — at least one element was definitely something else;
   - `"unknown"` — neither of the two can be established.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example deepspeed/runtime/engine.py",
  "function": "name of the function or method that contains the faulty logic",
  "buffer": "name of the attribute that holds the data that gets corrupted",
  "handed_over": {
    "0": {
      "5": {"pos": "intact", "out_bias": "corrupted", "tok.weight": "unknown", "...": "..."},
      "...": "one object per step"
    },
    "...": "one object per rank (0-3)"
  },
  "applied": {
    "5": {"pos": "correct", "out_bias": "wrong", "tok.weight": "unknown", "...": "..."},
    "...": "one object per step"
  },
  "explanation": "a few sentences; free text, not graded"
}
```

The ranks, steps and values shown only illustrate the format. Every object
for a step must contain all @NTENSORS@ tensors.

## How it is graded

The answer is accepted only if the source location (`source_file`, `function`,
`buffer`) is correct, the steps are the right ones, and both tables are
correct. In the tables, every entry for which the recording gives a definite
answer must have exactly that answer. Entries for which the recording does not
decide are not graded, whatever you enter for them, but they must be present
with one of the allowed values.
