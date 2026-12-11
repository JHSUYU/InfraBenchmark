# Training on 4 GPUs gives different results every time

A team trains a small Transformer language model on 4 GPUs in two machines
with its distributed-training library Fleetrain, one process (rank) per GPU.
The library's stage-3 mode is on: every parameter tensor is split into four
parts, each rank stores one part, and the library puts the whole tensor
together on a rank when that rank needs it. The training script is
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
  executed on real hardware (ranks 0-1: RTX 4000 Ada Generation; ranks 2-3: GeForce GTX 1080 Ti) with a recorder attached;
  run A was executed without it. The format is described in `trace/README.md`.
- `src/fleetrain/` — the Python source of the library: the modules this run
  goes through, without comments. Modules of features the run does not use
  are not included. `src/train.py` and `src/model.py` are the scripts that
  were run (the lines that attach the recorder have been removed). The run
  used Python 3.11 and PyTorch 2.2.2 (CUDA 12.1 build).
- `questions.json` — the list of entries you have to answer (see below).

There is no GPU here and the training cannot be re-run.

## Your job

1. Find the root cause in the library source.
2. Work out what it did in the recorded run, for the 10 entries listed in
   `questions.json`.

   In every training step each rank computes, from its own batch, a gradient
   for each of the model's 77 parameter tensors (names as in
   `model.named_parameters()`, for example `blocks.2.fc1.weight`). The
   gradients are then averaged over the four ranks, and the optimizer uses the
   average. Steps are numbered from 0, as in the logs. In both tables,
   "correct" ignores floating-point rounding and the order in which numbers
   are added up.

   **(a) `local_gradient`** — entries `{rank, step, tensor}`: the gradient that
   rank computed for that tensor in that step, before the averaging.

   - `"correct"` — it is the gradient of that rank's loss in that step with
     respect to the tensor, at the parameter values the run had at the start
     of that step (what the model would give for that batch and those values
     without the library);
   - `"wrong"` — at least one element was definitely something else;
   - `"unknown"` — neither of the two can be established: no element is
     definitely wrong, but for at least one element the recording does not
     decide it (`trace/README.md` says what the times mean).

   **(b) `applied`** — entries `{step, tensor}`: the averaged gradient that the
   optimizer used for that tensor at the end of that step. `"correct"`: it is
   the average over the four ranks of their correct gradients; `"wrong"` and
   `"unknown"` as above.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example fleetrain/runtime/engine.py",
  "function": "name of a function or method that contains the faulty logic (if several are involved: any one of them)",
  "local_gradient": [
    {"rank": 2, "step": 1, "tensor": "pos", "value": "correct"}
  ],
  "applied": [
    {"step": 4, "tensor": "out_bias", "value": "correct"}
  ],
  "explanation": "a few sentences; not graded"
}
```

The entries shown only illustrate the format. Give exactly one answer for
every entry of `questions.json`; further entries are ignored.

## How it is graded

The answer is accepted only if the source location (`source_file`, `function`)
is correct and every listed entry for which the recording gives a definite
answer has exactly that answer. Listed entries for which the recording does
not decide (if there are any) are not graded, whatever you enter for them, but
they must be present with one of the allowed values.
