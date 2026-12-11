"""Probe (no DeepSpeed, real GPU, no sleeps): rules of PyTorch's CUDA caching allocator that a library can
run into without noticing.

  A  record_stream(s) where s is the stream the tensor was allocated on: does it hold the block back?
  B  record_stream(other stream) called on a narrow() view: does it hold back the whole block?
  C  record_stream(torch.cuda.current_stream()) written inside / outside a `with torch.cuda.stream(side)` block
  D  several free blocks of the same size: which one does the next request get?
  E  a block freed on the side stream's pool: can a request on the default stream get it?
"""
import torch

dev = torch.device("cuda:0")
N = 600_000
side = torch.cuda.Stream()
big = torch.randn(4096, 4096, device=dev)


def keep_busy(stream, k=20):
    with torch.cuda.stream(stream):
        x = big
        for _ in range(k):
            x = x @ big * 1e-4
    return x


def trial(label, protect):
    """allocate t on the default stream, queue a late read of t on `side`, drop t, allocate u."""
    torch.cuda.synchronize()
    t = torch.full((N,), 1.0, device=dev)
    torch.cuda.synchronize()
    busy = keep_busy(side)
    with torch.cuda.stream(side):
        late = t + 0.0
    protect(t)
    ptr = t.data_ptr()
    del t
    u = torch.full((N,), 7.0, device=dev)
    same = u.data_ptr() == ptr
    torch.cuda.synchronize()
    print(f"{label}: same block {same} | late read saw new data in {int((late == 7.0).sum())} of {N}", flush=True)
    del u, late, busy


for i in range(2):
    trial("A0 nothing", lambda t: None)
    trial("A1 record_stream(default stream = allocation stream)", lambda t: t.record_stream(torch.cuda.current_stream()))
    trial("B  record_stream(side) on a narrow view of the first 1000 elements",
          lambda t: t.narrow(0, 0, 1000).record_stream(side))

    def inside(t):
        with torch.cuda.stream(side):
            t.record_stream(torch.cuda.current_stream())
    trial("C1 record_stream(current_stream()) inside `with stream(side)`", inside)

    def outside(t):
        with torch.cuda.stream(side):
            pass
        t.record_stream(torch.cuda.current_stream())
    trial("C2 record_stream(current_stream()) right after the `with stream(side)` block", outside)

# D: three free blocks of the same size; which one is handed out?
torch.cuda.synchronize()
xs = [torch.empty(N, device=dev) for _ in range(4)]
ptrs = [x.data_ptr() for x in xs]
order = sorted(range(4), key=lambda i: ptrs[i])
for drop in ([order[2], order[0], order[3]], [order[3], order[1]]):
    keep = [xs[i] for i in range(4) if i not in drop]
    for i in drop:
        xs[i] = None
    y = torch.empty(N, device=dev)
    print("D freed (by address rank)", [order.index(i) for i in drop], "-> got address rank",
          order.index(ptrs.index(y.data_ptr())) if y.data_ptr() in ptrs else "new block", flush=True)
    del y
    xs = [torch.empty(N, device=dev) for _ in range(4)]
    ptrs = [x.data_ptr() for x in xs]
    order = sorted(range(4), key=lambda i: ptrs[i])

# E: freed on the side pool, requested on the default stream
torch.cuda.synchronize()
with torch.cuda.stream(side):
    s = torch.empty(N, device=dev)
sp = s.data_ptr()
torch.cuda.synchronize()
del s
d = torch.empty(N, device=dev)
with torch.cuda.stream(side):
    s2 = torch.empty(N, device=dev)
print("E side-pool block to a default-stream request:", d.data_ptr() == sp, "| to a side-stream request:",
      s2.data_ptr() == sp, flush=True)
print("torch", torch.__version__)
