"""A small causal Transformer language model.

    tokens -> token embedding + position embedding
           -> 6 x [ h + attention(ln1(h)) ; h + fc2(gelu(fc1(ln2(h)))) ]   (hidden width of fc1 differs per block)
           -> ln_f -> logits = h @ token_embedding^T + out_bias

The output projection shares its weight with the token embedding. Every attention layer has one extra learned
key/value slot (a "sink") in front of the sequence that every position may attend to, so that a position is never
forced to put all its weight on the tokens before it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):

    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.sink = nn.Parameter(torch.empty(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, h, mask):
        x = self.ln1(h)
        kv = torch.cat([self.sink.expand(x.shape[0], -1, -1), x], dim=1)
        a, _ = self.attn(x, kv, kv, attn_mask=mask)
        h = h + a
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class TinyLM(nn.Module):

    def __init__(self, vocab=4096, dim=256, heads=4, hidden=(1024, 256, 1280, 384, 512, 768), context=32, init=True):
        super().__init__()
        self.vocab, self.context = vocab, context
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.empty(context, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, h) for h in hidden])
        self.ln_f = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.empty(vocab))
        # True = may not attend; column 0 is the sink, the rest is causal
        mask = torch.zeros(context, context + 1, dtype=torch.bool)
        mask[:, 1:] = torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)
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
            h = blk(h, self.mask[:n, :n + 1])
        logits = F.linear(self.ln_f(h), self.tok.weight, self.out_bias)
        return F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1))
