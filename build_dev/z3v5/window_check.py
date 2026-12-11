"""CPU check of the v5 model: replace, in the backward pass only, one third (q, k or v) of an attention input
projection by other numbers, and see which gradients change (exactly)."""
import sys, torch
sys.path.insert(0, "repro/z3")
from model import TinyLM
import torch.nn as nn
# The library's module hooks hand the attention three different tensor objects (as in the real run): emulate that,
# so that PyTorch's attention takes the same path (three views of in_proj_weight).
_orig = nn.MultiheadAttention.forward
nn.MultiheadAttention.forward = lambda self, q, k, v, **kw: _orig(self, q.view_as(q), k.view_as(k), v.view_as(v), **kw)
torch.manual_seed(0)
m = TinyLM()
tok = torch.randint(4096, (4, 32)); tgt = torch.randint(4096, (4, 32))


def grads(block=None, part=None):
    m.zero_grad()
    W = m.blocks[block].attn.in_proj_weight if block is not None else None
    def pack(t):
        return t
    def unpack(t):
        if W is not None and t.dim() == 2 and t.shape == (256, 256) and t.untyped_storage().data_ptr() == W.untyped_storage().data_ptr():
            off = (t.data_ptr() - W.data_ptr()) // 4 // 65536
            if "qkv"[off] == part:
                return torch.randn_like(t)
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = m(tok, tgt)
    loss.backward()
    return {n: p.grad.clone() for n, p in m.named_parameters()}


ref = grads()
for b in (0, 1):
    for part in "qkv":
        g = grads(b, part)
        changed = [n for n in ref if not torch.equal(ref[n], g[n])]
        print(f"block {b} third {part}: {len(changed)} gradients change:",
              [n for n in changed if n.startswith(f"blocks.{b}.") or not n.startswith("blocks")][:8])
