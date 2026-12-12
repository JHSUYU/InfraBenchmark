"""CPU check of the v6 model at its initial weights (step 0): replace, in the backward pass only, one third (q, k or
v) of an attention input projection by other numbers, and count the gradients that change (exactly).
Also once after one SGD step (lr 0.5), as at step 1."""
import sys, torch
import torch.nn as nn
sys.path.insert(0, "repro/z3")
from model import TinyLM
_orig = nn.MultiheadAttention.forward
nn.MultiheadAttention.forward = lambda self, q, k, v, **kw: _orig(self, q.view_as(q), k.view_as(k), v.view_as(v), **kw)
torch.manual_seed(0)
m = TinyLM()
tok = torch.randint(4096, (4, 32)); tgt = torch.randint(4096, (4, 32))


def grads(block=None, part=None):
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


for when in ("step 0", "step 1"):
    ref = grads()
    for b in range(6):
        for part in ("q", "k", "v", "qkv"):
            g = grads(b, part)
            print(when, f"block {b} third {part}: {sum(not torch.equal(ref[n], g[n]) for n in ref)} gradients change")
    with torch.no_grad():
        for p in m.parameters():
            p -= 0.5 * ref[[n for n, q in m.named_parameters() if q is p][0]]
