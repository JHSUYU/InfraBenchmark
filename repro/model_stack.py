"""The first model of this project: 12 identical residual blocks.

Used for the recordings in runs/step1 .. runs/v2 (task versions 1 and 2, see git
history). The current task uses repro/model.py. Kept for reference only.
"""
import torch
import torch.nn as nn


class Block(nn.Module):

    def __init__(self, dim, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.scale = scale

    def forward(self, h):
        return h + self.scale * torch.tanh(h @ self.weight + self.bias)


class ResidualStack(nn.Module):

    def __init__(self, n_layer=12, dim=512):
        super().__init__()
        # Residual scale grows with depth so that per-block gradients are clearly distinct.
        self.blocks = nn.ModuleList([Block(dim, 0.05 * (k + 1)) for k in range(n_layer)])
        self.reset_parameters()

    def reset_parameters(self):
        g = torch.Generator().manual_seed(1234)
        for blk in self.blocks:
            dim = blk.weight.shape[0]
            with torch.no_grad():
                blk.weight.copy_(torch.randn(dim, dim, generator=g) / dim**0.5)
                blk.bias.zero_()

    def forward(self, x, y):
        h = x
        for blk in self.blocks:
            h = blk(h)
        return torch.nn.functional.mse_loss(h, y)
