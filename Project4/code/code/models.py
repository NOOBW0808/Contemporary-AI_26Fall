"""Shared GRU variants and a Transformer built from Q/K/V attention blocks."""
import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CORE = ("rnn", "rnn_attention", "transformer")
PROBES = ("rnn_narrow", "bigru", "luong")
MODELS = CORE + PROBES + ("tied",)  # Optional standalone weight-sharing experiment.


class Attention(nn.Module):
    def __init__(self, hidden, kind="additive"):
        super().__init__()
        self.kind = kind
        self.key = nn.Linear(hidden, hidden, bias=False)
        if kind == "additive":
            self.query = nn.Linear(hidden, hidden, bias=False)
            self.energy = nn.Linear(hidden, 1, bias=False)

    def forward(self, query, memory, pad):
        # query [B,T,H], memory [B,S,H]; source padding never receives mass.
        key = self.key(memory)
        if self.kind == "general":
            score = query @ key.transpose(-2, -1)
        else:
            score = self.energy(torch.tanh(self.query(query).unsqueeze(2)
                                          + key.unsqueeze(1))).squeeze(-1)
        weights = score.masked_fill(pad[:, None, :], float("-inf")).softmax(-1)
        return weights @ memory, weights


class RNN(nn.Module):
    def __init__(self, sv, tv, name="rnn", dim=128, hidden=256, dropout=.2):
        super().__init__()
        if name not in MODELS or name == "transformer":
            raise ValueError(f"Unknown recurrent model: {name}")
        self.attentive = name not in ("rnn", "rnn_narrow")
        self.bidirectional = name == "bigru"
        self.src_emb = nn.Embedding(sv, dim, padding_idx=0)
        self.tgt_emb = nn.Embedding(tv, dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.enc = nn.GRU(dim, hidden, batch_first=True,
                          bidirectional=self.bidirectional)
        width = hidden * (2 if self.bidirectional else 1)
        self.memory_proj = nn.Linear(width, hidden) if width != hidden else nn.Identity()
        self.bridge = nn.Linear(width, hidden)
        self.dec = nn.GRU(dim, hidden, batch_first=True)
        if self.attentive:
            self.attn = Attention(hidden, "general" if name == "luong" else "additive")
            self.combine = nn.Linear(2 * hidden, hidden)
        self.projection = nn.Linear(hidden, dim)
        self.output = nn.Linear(dim, tv)
        if name == "tied":
            self.output.weight = self.tgt_emb.weight

    def encode(self, src):
        lengths = src.ne(0).sum(1).cpu()
        packed = pack_padded_sequence(self.drop(self.src_emb(src)), lengths,
                                      batch_first=True, enforce_sorted=False)
        out, state = self.enc(packed)
        memory, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        state = state.transpose(0, 1).reshape(src.size(0), -1)
        hidden = torch.tanh(self.bridge(state)).unsqueeze(0)
        return self.memory_proj(memory), hidden

    def decode(self, tokens, hidden, memory, pad):
        y, hidden = self.dec(self.drop(self.tgt_emb(tokens)), hidden)
        weights = None
        if self.attentive:
            ctx, weights = self.attn(y, memory, pad)
            y = torch.tanh(self.combine(torch.cat((y, ctx), -1)))
        logits = self.output(self.drop(torch.tanh(self.projection(y))))
        return logits, hidden, weights

    def forward(self, src, prefix, *, return_attention=False):
        memory, hidden = self.encode(src)
        logits, _, weights = self.decode(prefix, hidden, memory, src.eq(0))
        return (logits, weights) if return_attention else logits

    @torch.no_grad()
    def generate(self, src, max_len=60):
        memory, hidden = self.encode(src)
        token = src.new_full((src.size(0), 1), 2)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        tokens, alignments = [], []
        for _ in range(max_len):
            logits, hidden, weights = self.decode(token, hidden, memory, src.eq(0))
            token = logits[:, -1].argmax(-1).masked_fill(done, 0).unsqueeze(1)
            done |= token[:, 0].eq(3)
            tokens.append(token)
            if weights is not None:
                alignments.append(weights)
            if done.all():
                break
        return torch.cat(tokens, 1), torch.cat(alignments, 1) if alignments else None


class MultiHeadAttention(nn.Module):
    """Explicit scaled dot-product attention; True mask entries are blocked."""
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.width = heads, dim // heads
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, pad, causal=False, *, capture=False):
        def split(x):
            return x.reshape(x.size(0), x.size(1), self.heads, self.width).transpose(1, 2)
        q, k, v = split(self.q(query)), split(self.k(key)), split(self.v(value))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.width)
        scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
        if causal:
            mask = torch.ones(q.size(2), k.size(2), device=q.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = scores.softmax(-1)
        # Capture only on demand, with no training graph retained between calls.
        if capture:
            self.alignment = weights.detach().mean(1)
        x = self.dropout(weights) @ v
        return self.out(x.transpose(1, 2).contiguous().flatten(2))


class Block(nn.Module):
    def __init__(self, dim, heads, ff, dropout, decoder=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(dim, heads, dropout)
        self.cross_attn = MultiHeadAttention(dim, heads, dropout) if decoder else None
        self.ffn = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(ff, dim))
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(3 if decoder else 2)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, memory=None, src_pad=None, *, capture=False):
        y = self.norms[0](x)
        x = x + self.drop(self.self_attn(y, y, y, pad, causal=memory is not None))
        if memory is not None:
            x = x + self.drop(self.cross_attn(self.norms[1](x), memory, memory, src_pad, capture=capture))
        return x + self.drop(self.ffn(self.norms[-1](x)))


class Transformer(nn.Module):
    def __init__(self, sv, tv, dim=128, hidden=256, dropout=.2):
        super().__init__()
        self.dim = dim
        self.src_emb, self.tgt_emb = nn.Embedding(sv, dim, 0), nn.Embedding(tv, dim, 0)
        pos = torch.arange(512).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
        pe = torch.zeros(512, dim)
        pe[:, 0::2], pe[:, 1::2] = (pos * freq).sin(), (pos * freq).cos()
        self.register_buffer("pe", pe)
        self.encoder = nn.ModuleList([Block(dim, 4, hidden, dropout) for _ in range(2)])
        self.decoder = nn.ModuleList([Block(dim, 4, hidden, dropout, True) for _ in range(2)])
        self.en_norm, self.de_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.output = nn.Linear(dim, tv)
        self.drop = nn.Dropout(dropout)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)

    def embed(self, tokens, table):
        return self.drop(table(tokens) * math.sqrt(self.dim) + self.pe[:tokens.size(1)])

    def encode(self, src):
        x = self.embed(src, self.src_emb)
        for layer in self.encoder:
            x = layer(x, src.eq(0))
        return self.en_norm(x)

    def decode(self, prefix, memory, src_pad, *, capture=False):
        x = self.embed(prefix, self.tgt_emb)
        for layer in self.decoder:
            x = layer(x, prefix.eq(0), memory, src_pad, capture=capture and layer is self.decoder[-1])
        return self.output(self.de_norm(x))

    def forward(self, src, prefix, *, return_attention=False):
        logits = self.decode(prefix, self.encode(src), src.eq(0), capture=return_attention)
        if return_attention:
            cross = self.decoder[-1].cross_attn
            weights = cross.alignment
            del cross.alignment
            return logits, weights
        return logits

    @torch.no_grad()
    def generate(self, src, max_len=60):
        memory = self.encode(src)
        prefix = src.new_full((src.size(0), 1), 2)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            token = self.decode(prefix, memory, src.eq(0))[:, -1].argmax(-1)
            token = token.masked_fill(done, 0)
            done |= token.eq(3)
            prefix = torch.cat((prefix, token[:, None]), 1)
            if done.all():
                break
        return prefix[:, 1:], None


def make_model(name, sv, tv, hidden, dropout):
    return (Transformer(sv, tv, hidden=hidden, dropout=dropout) if name == "transformer"
            else RNN(sv, tv, name, hidden=hidden, dropout=dropout))


def matched_hidden(name, sv, tv, budget):
    """Match every architecture to a common parameter budget without counting tied weights twice."""
    if name == "rnn_narrow":
        # Match the attention GRU's state width, deliberately not its parameter count.
        return matched_hidden("rnn_attention", sv, tv, budget)
    with torch.random.fork_rng(devices=[]):
        sizes = range(128, 1025, 64) if name == "transformer" else range(64, 449, 16)
        counts = [(abs(sum(p.numel() for p in make_model(name, sv, tv, h, .2).parameters())
                       - budget), h) for h in sizes]
    return min(counts)[1]
