"""CPU check (PyTorch 2.2.2 unchanged): with F.linear replaced by an autograd Function that saves the weight it is
given (as deepspeed.zero.Init does), does nn.MultiheadAttention's backward read the in_proj weight's CURRENT data
(self-attention: query is key is value) or the memory it had at forward time (query is not key)?"""
import torch, torch.nn.functional as F

class LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b=None):
        ctx.save_for_backward(x, w, b)
        out = x.matmul(w.t())
        return out + b if b is not None else out
    @staticmethod
    def backward(ctx, g):
        x, w, b = ctx.saved_tensors
        gx = g.matmul(w)
        gw = g.reshape(-1, g.shape[-1]).t().matmul(x.reshape(-1, x.shape[-1]))
        gb = g.reshape(-1, g.shape[-1]).sum(0) if b is not None else None
        return gx, gw, gb

orig = F.linear
F.linear = lambda x, w, b=None: LinearFn.apply(x, w, b)

def run(case, tamper):
    torch.manual_seed(0)
    m = torch.nn.MultiheadAttention(16, 2, batch_first=True)
    x = torch.randn(2, 5, 16, requires_grad=True)
    if case == "self":
        out, _ = m(x, x, x, need_weights=False)
    else:
        k = x * 1.0  # same values, another tensor object
        out, _ = m(x, k, k, need_weights=False)
    if tamper:  # what the buffer pool does: the old memory is gathered into for another weight, the parameter
        old = m.in_proj_weight.data     # gets a fresh copy of its own values
        fresh = old.clone()
        old.copy_(torch.randn_like(old))
        m.in_proj_weight.data = fresh
    out.sum().backward()
    return x.grad.clone()

for case in ("self", "query_is_not_key"):
    ref, tam = run(case, False), run(case, True)
    print(f"{case:18s} input gradient changed by overwriting the old memory: {not torch.allclose(ref, tam)}"
          f" (max diff {(ref - tam).abs().max().item():.3g})")
print("torch", torch.__version__)
