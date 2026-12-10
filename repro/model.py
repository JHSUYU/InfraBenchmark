"""Residual MLP with blocks of different widths.

    x -> in_proj -> [ h + gamma_k * fc2_k(tanh(fc1_k(h))) ]  for k = 0..5 -> head

Every block has its own hidden width, so the parameter tensors have very
different sizes (from 48 to 286720 elements). gamma_k is a learnable per-channel
scale of the residual branch.
"""
import torch
import torch.nn as nn

HIDDEN = (128, 640, 256, 896, 192, 448)


class Block(nn.Module):

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.empty(dim))

    def forward(self, h):
        return h + self.gamma * self.fc2(torch.tanh(self.fc1(h)))


class MixedMLP(nn.Module):

    def __init__(self, in_dim=160, dim=320, out_dim=48, hidden=HIDDEN):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList([Block(dim, h) for h in hidden])
        self.head = nn.Linear(dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        # Same initial weights in every process and every run.
        g = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith("gamma"):
                    p.fill_(0.5)
                elif p.dim() == 2:
                    p.copy_(torch.randn(p.shape, generator=g) / p.shape[1]**0.5)
                else:
                    p.copy_(0.1 * torch.randn(p.shape, generator=g))

    def forward(self, x, y):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return torch.nn.functional.mse_loss(self.head(h), y)
