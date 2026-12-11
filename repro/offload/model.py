"""A small causal Transformer language model.

    tokens -> token embedding + position embedding
           -> 6 x [ h + attention(ln1(h)) ; h + fc2(gelu(fc1(ln2(h)))) ]   (hidden width of fc1 differs per block)
           -> ln_f -> logits = h @ token_embedding^T + out_bias

The output projection shares its weight with the token embedding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):

    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, h, mask):
        x = self.ln1(h)
        h = h + self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class TinyLM(nn.Module):

    def __init__(self, vocab=4096, dim=256, heads=4, hidden=(768, 1280, 512, 1536, 1024, 640), context=32,
                 tied=True):
        super().__init__()
        self.vocab, self.context = vocab, context
        self.tok = nn.Embedding(vocab, dim)
        self.head = None if tied else nn.Linear(dim, vocab, bias=False)
        self.pos = nn.Parameter(torch.empty(context, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, h) for h in hidden])
        self.ln_f = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.empty(vocab))
        self.register_buffer("mask", torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1),
                             persistent=False)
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
        logits = F.linear(self.ln_f(h), self.tok.weight if self.head is None else self.head.weight, self.out_bias)
        return F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1))
