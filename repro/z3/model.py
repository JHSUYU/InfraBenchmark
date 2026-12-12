"""A small causal Transformer language model.

    tokens -> token embedding + position embedding
           -> 6 x [ h + attention(ln1(h)) ; h + fc2(gelu(fc1(ln2(h)))) ]
           -> ln_f -> logits = h @ token_embedding^T + out_bias

The output projection shares its weight with the token embedding. The attention of block k is local: a position
sees the last windows[k] positions up to and including itself (1, 2, 4, ... - the first block sees only its own
position, the last one the whole context). An attention layer whose window holds more than one position has one
extra learned key/value slot (a "sink") in front of the sequence that every position may attend to, so that a
position is never forced to put all its weight on the tokens before it.

The blocks are made by copying one initialised block: all blocks start with the same weights as block 0 (block 0
has no sink; the other blocks share one initial sink), except that blocks 1, 3 and 5 start as the identity: the
output projection of their attention and their fc2 start at zero.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):

    def __init__(self, dim, heads, hidden, window, context):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        # (no sink in a block whose window is a single position)
        self.sink = nn.Parameter(torch.empty(1, 1, dim)) if window > 1 else None
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        # True = may not attend. Position t sees positions t-window+1 .. t (and the sink, column 0, if there is one).
        t = torch.arange(context)
        mask = (t[None, :] > t[:, None]) | (t[None, :] <= t[:, None] - window)
        if self.sink is not None:
            mask = torch.cat([torch.zeros(context, 1, dtype=torch.bool), mask], dim=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, h):
        n = h.shape[1]
        x = self.ln1(h)
        if self.sink is None:
            a, _ = self.attn(x, x, x, attn_mask=self.mask[:n, :n])
        else:
            kv = torch.cat([self.sink.expand(x.shape[0], -1, -1), x], dim=1)
            a, _ = self.attn(x, kv, kv, attn_mask=self.mask[:n, :n + 1])
        h = h + a
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class TinyLM(nn.Module):

    def __init__(self, vocab=1024, dim=320, heads=4, hidden=(1024, 1024, 1024, 1024, 1024, 1024),
                 windows=(1, 2, 4, 8, 16, 32), context=32, init=True):
        super().__init__()
        self.vocab, self.context = vocab, context
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.empty(context, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, h, w, context) for h, w in zip(hidden, windows)])
        self.ln_f = nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.empty(vocab))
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
            # every block a copy of block 0 (the sinks: of block 1's), blocks 1, 3, 5 starting as the identity
            src = dict(self.blocks[0].named_parameters())
            src["sink"] = self.blocks[1].sink
            for k, blk in enumerate(self.blocks):
                if k > 0:
                    for name, p in blk.named_parameters():
                        if p is not src[name]:
                            p.copy_(src[name])
                if k % 2 == 1:
                    for lin in (blk.attn.out_proj, blk.fc2):
                        lin.weight.zero_()
                        lin.bias.zero_()

    def forward(self, tokens, targets):
        n = tokens.shape[1]
        h = self.tok(tokens) + self.pos[:n]
        for blk in self.blocks:
            h = blk(h)
        logits = F.linear(self.ln_f(h), self.tok.weight, self.out_bias)
        return F.cross_entropy(logits.reshape(-1, self.vocab), targets.reshape(-1))
