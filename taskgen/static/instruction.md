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
  start somewhere in the middle of the run and continue until the training loop has finished. The format is described in `trace/README.md`.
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

   In every training step each rank computes a gradient for each of the
   model's @NTENSORS@ parameter tensors (names as in `model.named_parameters()`,
   for example `blocks.2.fc1.weight`) and hands it over to be averaged with
   the gradients of the other ranks. The averaged gradient is then applied to
   the weights. Steps are numbered from 0, as in the logs.

   An entry can only be answered if its step is completely contained in the
   trace files of all four ranks. For every other step the value is
   `"not_recorded"`, in both tables.

   **(a) `handed_over`** — entries `{rank, step, tensor}`: what that rank
   actually handed over for that tensor in that step.

   - `"intact"` — every element was what a correct run would hand over: the
     value this rank computed in this step for exactly that element, prepared
     for averaging exactly as intended;
   - `"corrupted"` — at least one element was definitely something else;
   - `"unknown"` — neither of the two can be established: no element is
     definitely wrong, but for at least one element the recorded times do not
     decide it (`trace/README.md` says what the times mean).

   **(b) `applied`** — entries `{step, tensor}`: the averaged gradient that
   was finally applied to that tensor in that step.

   - `"correct"` — every element was the average, over the four ranks, of the
     values the ranks computed in this step for exactly that element;
   - `"wrong"` — at least one element was definitely something else. In this
     case also give the two sets of ranks that are to blame (either may be
     empty, not both):
     - `bad_input_ranks` — exactly those ranks whose own contribution to this
       average was not, for every element, the value that rank computed in
       this step for exactly that element, prepared exactly as intended (the
       ranks for which `handed_over` would be `"corrupted"`);
     - `bad_output_ranks` — a tensor is applied piecewise: each rank applies
       the elements that belong to its share of the model. Exactly those
       ranks that applied, for at least one of their elements of this tensor,
       something that is definitely not the output of this step's averaging
       operation for that element — whatever went into that operation;
   - `"unknown"` — neither of the two can be established.

Write your answer to `/app/answer.json`:

```json
{
  "source_file": "path relative to src/, for example deepspeed/runtime/engine.py",
  "function": "name of the function or method in which the faulty behaviour starts",
  "handed_over": [
    {"rank": 0, "step": 5, "tensor": "pos", "value": "intact"},
    {"rank": 3, "step": 4, "tensor": "out_bias", "value": "corrupted"}
  ],
  "applied": [
    {"step": 5, "tensor": "pos", "value": "correct"},
    {"step": 4, "tensor": "out_bias", "value": "wrong", "bad_input_ranks": [1, 3], "bad_output_ranks": []}
  ],
  "explanation": "a few sentences; free text, not graded"
}
```

The entries shown only illustrate the format. Give exactly one answer for
every entry of `questions.json`; further entries are ignored.

## How it is graded

The answer is accepted only if the source location (`source_file`, `function`)
is correct and every listed entry for which the recording gives a definite
answer has exactly that answer (for `"wrong"` including the two exact sets of
ranks). A few of the listed entries are ones for which the recording does
not decide - the value, or one of the two sets of ranks; they are not graded,
whatever you enter for them, but they must be present with one of the allowed
values.
