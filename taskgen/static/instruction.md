# Training on 4 GPUs gives different results every time

A team trains a small residual MLP (blocks of different widths) on 4 GPUs with DeepSpeed, one process (rank)
per GPU. The training script is `src/train.py`, the model is `src/model.py`.

## Symptom

All random seeds are fixed, every rank sees exactly the same data in every run,
and `torch.use_deterministic_algorithms(True)` is set. Nevertheless two runs of
the identical command on the same machine produce different loss curves and
different final weights. Nothing crashes. No error or warning is printed.

## What you have

Everything is under `/app`:

- `logs/run_a.log`, `logs/run_b.log` — rank-0 training logs of two runs of the
  identical command.
- `trace/rank0.jsonl` … `trace/rank3.jsonl` — GPU activity trace of run B, one
  file per rank. Run B was executed on real hardware (4× RTX 2080 Ti) with a
  recorder attached; run A was executed without it. The files cover training
  steps @FIRST@ to @LAST@; step 0, which also contains one-time start-up work,
  has been cut off. The format is described in `trace/README.md`.
- `src/deepspeed/` — the Python source of the DeepSpeed library as installed for
  these runs. `src/train.py` and `src/model.py` are the scripts that were run
  (the lines that attach the recorder have been removed).

There is no GPU here and the training cannot be re-run.

## Your job

1. Find the root cause in the library source.
2. Work out what it did in the recorded run to **rank @RANK@ in training step
   @STEP@**.

   In every step each rank computes a gradient for each of the model's
   @NTENSORS@ parameter tensors (names as in `model.named_parameters()`, for
   example `blocks.3.fc1.weight`) and hands it over to be averaged with the
   gradients of the other ranks. For each of the @NTENSORS@ tensors, state what
   rank @RANK@ actually handed over for that tensor in step @STEP@:

   - `"intact"` — every element was what a correct run would hand over: the
     value rank @RANK@ computed in step @STEP@ for exactly that element,
     prepared for averaging exactly as intended;
   - `"corrupted"` — at least one element was definitely something else;
   - `"unknown"` — neither of the two can be established: no element is
     definitely wrong, but for at least one element the recorded times do not
     decide it.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example deepspeed/runtime/engine.py",
  "function": "name of the function or method that contains the faulty logic",
  "buffer": "name of the attribute that holds the data that gets corrupted",
  "handed_over": {
    "in_proj.weight": "intact",
    "in_proj.bias": "corrupted",
    "blocks.0.gamma": "unknown",
    "...": "one entry for each of the @NTENSORS@ tensors; the values shown here only illustrate the format"
  },
  "explanation": "a few sentences; free text, not graded"
}
```

## How it is graded

The answer is accepted only if the source location (`source_file`, `function`,
`buffer`) is correct and the `handed_over` table is correct. For the table,
every tensor for which the recording gives a definite answer must have exactly
that answer (`"intact"` or `"corrupted"`). Tensors for which the recording does
not decide are not graded, whatever you enter for them, but every one of the
@NTENSORS@ tensors must be present with one of the three values.
