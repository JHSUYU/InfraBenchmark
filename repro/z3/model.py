"""A small causal Transformer language model.

    tokens -> token embedding + position embedding
           -> 6 x [ h + attention(ln1(h)) ; h + fc2(gelu(fc1(ln2(h)))) ]
           -> ln_f -> logits = h @ token_embedding^T + out_bias

The output projection shares its weight with the token embedding. Attention computes queries, keys and values
with one fused projection.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))  # queries, keys, values stacked
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, mask):
        b, n, d = x.shape
        qkv = x @ self.in_proj_weight.t() + self.in_proj_bias
        q, k, v = qkv.view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.heads)
        att = att.masked_fill(mask, float("-inf")).softmax(dim=-1)
        return self.out_proj((att @ v).transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, h, mask):
        x = self.ln1(h)
        h = h + self.attn(x, mask)
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class TinyLM(nn.Module):

    def __init__(self, vocab=4096, dim=256, heads=4, layers=6, context=32, init=True):
        super().__init__()
        self.vocab, self.context = vocab, context
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.empty(context, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.empty(vocab))
        self.register_buffer("mask", torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1),
                             persistent=False)
        if init:  # (when the parameters are created already split across processes, the caller does it)
            self.reset_parameters()

    def reset_parameters(self):
        # Same initial weights in every process and every run.
        g = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if ".ln" in name or name.startswith("ln_f"):
                    p.fill_(1.0 if name.endswith("weight") else 0.0)
                elif p.dim() == 2:
                    p.copy_(0.05 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(0.02 * torch.randn(p.shape, generator=g))

    def forward(self, tokens, targets):
        n = tokens.shape[1]
        h = self.tok(tokens) + self.pos[:n]
        for blk in self.blocks:
            h = blk(h, self.mask[:n, :n])
        logits = F.linear(self.ln_f(h), self.tok.weight, self.out_bias)
        return F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1))
