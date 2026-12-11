"""Probe (no DeepSpeed): does PyTorch's CUDA caching allocator hand a freed block out again while another
stream still has queued work that uses it?  Real GPU, no sleeps."""
import torch

dev = torch.device("cuda:0")
N = 600_000
side = torch.cuda.Stream()
big = torch.randn(4096, 4096, device=dev)


def busy(stream, k):
    with torch.cuda.stream(stream):
        x = big
        for _ in range(k):
            x = x @ big * 1e-4  # queued work, several ms each
        return x


for case in ("allocated on default stream, read late on side stream",
             "allocated on side stream, read late on side stream"):
    for trial in range(3):
        torch.cuda.synchronize()
        if case.startswith("allocated on default"):
            t = torch.full((N,), 1.0, device=dev)
        else:
            with torch.cuda.stream(side):
                t = torch.full((N,), 1.0, device=dev)
        torch.cuda.synchronize()
        keep = busy(side, 20)  # side stream is now busy for a while
        with torch.cuda.stream(side):
            late = t + 0.0  # queued behind the busy work: reads t late
        ptr = t.data_ptr()
        del t  # last Python reference gone; the read is still queued
        u = torch.full((N,), 7.0, device=dev)  # default stream: runs at once
        same = u.data_ptr() == ptr
        torch.cuda.synchronize()
        print(f"{case} | trial {trial}: new tensor got the same block: {same} | "
              f"late read saw 7.0 in {int((late == 7.0).sum())} of {N} elements", flush=True)
        del u, late, keep
print("torch", torch.__version__)
