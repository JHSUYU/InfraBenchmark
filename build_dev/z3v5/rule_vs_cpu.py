"""Compare the replay's rule (tracer/replay_z3.py grad_labels) with exact CPU gradients of the model: for every
block, every third (q, k, v, all three), at step 0 (initial weights) and after 1 and 2 SGD steps (lr 0.5): the set
of gradients that change when the backward pass reads other numbers there."""
import sys, torch
import torch.nn as nn
sys.path.insert(0, "repro/z3"); sys.path.insert(0, "tracer")
from model import TinyLM
import replay_z3
_orig = nn.MultiheadAttention.forward
nn.MultiheadAttention.forward = lambda self, q, k, v, **kw: _orig(self, q.view_as(q), k.view_as(k), v.view_as(v), **kw)
torch.manual_seed(0)
m = TinyLM()
names = [n for n, _ in m.named_parameters()]
tok = torch.randint(4096, (4, 32)); tgt = torch.randint(4096, (4, 32))


def grads(block=None, part=""):
    m.zero_grad()
    W = m.blocks[block].attn.in_proj_weight if block is not None else None
    def unpack(t):
        if W is not None and t.dim() == 2 and t.shape == (256, 256) and t.untyped_storage().data_ptr() == W.untyped_storage().data_ptr():
            if "qkv"[(t.data_ptr() - W.data_ptr()) // 4 // 65536] in part:
                return torch.randn_like(t)
        return t
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, unpack):
        loss = m(tok, tgt)
    loss.backward()
    return {n: p.grad.clone() for n, p in m.named_parameters()}


bad = 0
for step in range(3):
    ref = grads()
    for b in range(6):
        for part in ("q", "k", "v", "qkv"):
            g = grads(b, part)
            cpu = {n for n in names if not torch.equal(ref[n], g[n])}
            reads = {f"blocks.{b}.attn.in_proj_weight#{c}": "wrong" for c in part}
            lab = replay_z3.grad_labels(reads, names, step=step)
            rule = {n for n, v in lab.items() if v == "wrong"}
            if cpu != rule:
                bad += 1
                print(f"step {step} block {b} {part}: cpu-only {sorted(cpu - rule)} rule-only {sorted(rule - cpu)}")
    with torch.no_grad():
        for n, p in m.named_parameters():
            p -= 0.5 * ref[n]
print("cases that differ:", bad, "of", 3 * 6 * 4)
