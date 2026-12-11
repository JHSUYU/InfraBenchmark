# Training on 4 GPUs gives different results every time

A team trains a small Transformer language model on 4 GPUs in two machines
with its distributed-training library DeepSpeed, one process (rank) per GPU. The
optimizer runs on the CPU, and every training step accumulates the gradients
of @ACCUM@ micro-batches before the weights are updated. The training script is
`src/train.py`, the model is `src/model.py`.

## Symptom

All random seeds are fixed, every run sees exactly the same data, and
`torch.use_deterministic_algorithms(True)` is set. Nevertheless two runs of
the identical command on the same machines produce different loss curves and
different final weights. Nothing crashes. No error or warning is printed.

## What you have

Everything is under `/app`:

- `logs/run_a.log`, `logs/run_b.log` — rank-0 training logs of two runs of the
  identical command.
- `trace/rank0.jsonl` … `trace/rank3.jsonl` — GPU activity trace of run B, one
  file per rank, from the start of the training loop to its end. Run B was
  executed on real hardware (@HARDWARE@) with a recorder attached;
  run A was executed without it. The format is described in `trace/README.md`.
- `src/deepspeed/` — the Python source of the library: the modules this run
  goes through, without comments. Modules of features the run does not use
  are not included. `src/train.py` and `src/model.py` are the scripts that
  were run (the lines that attach the recorder have been removed). The run
  used Python 3.11 and PyTorch 2.2.2 (CUDA 12.1 build).
- `questions.json` — the list of entries you have to answer (see below).

There is no GPU here and the training cannot be re-run.

## Your job

1. Find the root cause in the library source.
2. Work out what it did in the recorded run, for the @NQUESTIONS@ entries listed in
   `questions.json`.

   In every micro-batch each rank computes a gradient for each of the model's
   @NTENSORS@ parameter tensors (names as in `model.named_parameters()`, for
   example `blocks.2.fc1.weight`), and the gradients are averaged over the four
   ranks. Each rank is responsible for a part of the elements of the
   parameters (the library decides which; a tensor can be split between two
   ranks). For its part, a rank sums the averaged gradients of the
   micro-batches of a step, and at the end of the step the optimizer uses that
   sum. Steps are numbered from 0, as in the logs; the micro-batches of a step
   are numbered 0 … @LASTMICRO@. Every listed entry names a rank that is
   responsible for at least one element of the tensor. In all three tables,
   "correct" ignores floating-point rounding and the library's own scaling of
   the loss.

   **(a) `kept`** — entries `{rank, step, micro_batch, tensor}`, with
   `micro_batch` smaller than @LASTMICRO@: the sum that rank holds for its part
   of the tensor once that micro-batch is done.

   - `"correct"` — every element of the rank's part is the sum, over the
     micro-batches 0 … `micro_batch` of that step, of the average over the four
     ranks of the gradients they computed for exactly that element;
   - `"wrong"` — at least one element of the rank's part was definitely
     something else;
   - `"unknown"` — neither of the two can be established: no element is
     definitely wrong, but for at least one element the recording does not
     decide it (`trace/README.md` says what the times mean).

   **(b) `handed_over`** — entries `{rank, step, tensor}`: the sum that
   arrived in the optimizer's gradient buffer on the host for that rank's part
   of the tensor at the end of that step. `"correct"`: every element is the
   sum, over all @ACCUM@ micro-batches of the step, of the average over the four
   ranks; `"wrong"` and `"unknown"` as above.

   **(c) `applied`** — entries `{step, tensor}`: the gradient that the
   optimizer's update of that step actually used for the whole tensor (all
   ranks' parts together, after everything the library does with the sums
   before the update). `"correct"`: every element is what it would have used
   if every rank had handed over correct sums for all tensors in that step;
   `"wrong"` and `"unknown"` as above.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example deepspeed/runtime/engine.py",
  "function": "name of a function or method that contains the faulty logic (if several are involved: any one of them)",
  "kept": [
    {"rank": 2, "step": 1, "micro_batch": 0, "tensor": "pos", "value": "correct"}
  ],
  "handed_over": [
    {"rank": 0, "step": 5, "tensor": "pos", "value": "wrong"}
  ],
  "applied": [
    {"step": 4, "tensor": "out_bias", "value": "correct"}
  ],
  "explanation": "a few sentences; free text, not graded"
}
```

The entries shown only illustrate the format. Give exactly one answer for
every entry of `questions.json`; further entries are ignored.

## How it is graded

The answer is accepted only if the source location (`source_file`, `function`)
is correct and every listed entry for which the recording gives a definite
answer has exactly that answer. Some of the listed entries may be ones for
which the recording does not decide; those are not graded, whatever you enter
for them, but they must be present with one of the allowed values.
