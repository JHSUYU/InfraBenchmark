"""Compare runs: per-step loss and final weights, bit by bit.

usage: compare.py REFERENCE_DIR OTHER_DIR [OTHER_DIR ...]
"""
import os
import re
import sys

import torch


def read_losses(run_dir):
    out = []
    for line in open(os.path.join(run_dir, "train.log")):
        m = re.match(r"step (\d+) \| loss ([0-9.eE+-]+)", line)
        if m:
            out.append(float(m.group(2)))
    return out


def main():
    ref_dir, others = sys.argv[1], sys.argv[2:]
    ref_w = torch.load(os.path.join(ref_dir, "final_weights.pt"))
    ref_l = read_losses(ref_dir)
    print(f"reference: {ref_dir}  final loss {ref_l[-1]:.9f}")
    for d in others:
        w = torch.load(os.path.join(d, "final_weights.pt"))
        l = read_losses(d)
        identical = all(torch.equal(ref_w[k], w[k]) for k in ref_w)
        max_abs = max((ref_w[k] - w[k]).abs().max().item() for k in ref_w)
        n_blocks_diff = sum(1 for k in ref_w if k.endswith("weight") and not torch.equal(ref_w[k], w[k]))
        n_blocks = sum(1 for k in ref_w if k.endswith("weight"))
        first_div = next((i for i, (a, b) in enumerate(zip(ref_l, l)) if a != b), None)
        print(f"{d}: bit_identical={identical} max_abs_weight_diff={max_abs:.6e} "
              f"blocks_with_different_weight={n_blocks_diff}/{n_blocks} "
              f"first_step_with_different_loss={first_div} final_loss={l[-1]:.9f} "
              f"(reference {ref_l[-1]:.9f})")


if __name__ == "__main__":
    main()
