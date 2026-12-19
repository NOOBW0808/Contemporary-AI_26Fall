"""Incremental GRU / Transformer decoding, batched beams and n-best consensus."""
import math
from collections import Counter

import torch
from torch.nn import functional as F
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

from fit import BOS, EOS, PAD, Transformer

tokenize = Tokenizer13a()


def heads(x, attention):
    return x.view(x.size(0), x.size(1), attention.heads, attention.width).transpose(1, 2)


def key_value(a, x):
    return torch.stack([heads(a.k(x), a), heads(a.v(x), a)], dim=1)


def attend(a, query, kv, mask=None):
    k, v = kv.unbind(1)
    out = F.scaled_dot_product_attention(heads(a.q(query), a), k, v, attn_mask=mask)
    return a.out(out.transpose(1, 2).flatten(2))


class Decoder:
    """Static source memory is identical within a beam. Only target state needs reordering."""

    def __init__(self, net, src, width, cached=True):
        self.net = net
        self.pad = src.eq(PAD).repeat_interleave(width, 0)
        self.cached = cached
        self.state = None
        self.recurrent = not isinstance(net, Transformer)
        if self.recurrent:
            mem, hidden = net.encode(src)
            self.state = hidden.repeat_interleave(width, 1)
            self.memory = mem.repeat_interleave(width, 0)
        else:
            mem = net.encode(src)
            if cached:
                self.cross = [key_value(layer.cross_attn, mem).repeat_interleave(width, 0)
                              for layer in net.decoder]
                self.allowed = ~self.pad[:, None, None, :]
            else:
                self.memory = mem.repeat_interleave(width, 0)

    def advance(self, prefix):
        net = self.net
        if self.recurrent:
            logits, self.state, _ = net.decode(prefix[:, -1:], self.state, self.memory, self.pad)
            return logits[:, -1]
        if not self.cached:
            return net.decode(prefix, self.memory, self.pad)[:, -1]

        pos = prefix.size(1) - 1
        if pos != (0 if self.state is None else self.state.size(-2)):
            raise ValueError("Cache and prefix are out of sync")
        x = net.tgt_emb(prefix[:, -1:]) * math.sqrt(net.dim) + net.pe[pos]
        cache = []
        for i, block in enumerate(net.decoder):
            q = block.norms[0](x)
            kv = key_value(block.self_attn, q)
            if self.state is not None:
                kv = torch.cat((self.state[:, i], kv), dim=-2)
            cache.append(kv)
            x = x + attend(block.self_attn, q, kv)
            x = x + attend(block.cross_attn, block.norms[1](x), self.cross[i], self.allowed)
            x = x + block.ffn(block.norms[2](x))
        self.state = torch.stack(cache, dim=1)
        return net.output(net.de_norm(x))[:, 0]

    def reorder(self, parents):
        if self.state is not None:
            self.state = self.state.index_select(1 if self.recurrent else 0, parents)


@torch.inference_mode()
def search(nets, src, width=8, limit=64, alpha=1., cached=True):
    """Prune by length-normalized log probability, retaining ended beams at fixed length."""
    if width < 1 or limit < 1 or not nets or any(m.training for m in nets):
        raise ValueError("Positive width and limit, and at least one eval-mode model required")
    decoders = [Decoder(m, src, width, cached) for m in nets]
    n = len(src)
    base = torch.arange(n, device=src.device)[:, None] * width
    ids = src.new_full((n*width, 1), BOS)
    raw = torch.full((n, width), -torch.inf, device=src.device)
    raw[:, 0] = 0.
    length = src.new_zeros(n, width)
    done = length.bool()
    for _ in range(limit):
        logs = [d.advance(ids).float().log_softmax(-1) for d in decoders]
        scores = logs[0] if len(logs) == 1 else torch.stack(logs).logsumexp(0) - math.log(len(logs))
        scores[:, PAD] = scores[:, BOS] = -torch.inf
        scores.masked_fill_(done.reshape(-1, 1), -torch.inf)
        scores[:, EOS] = torch.where(done.flatten(), 0., scores[:, EOS])
        # Each parent can contribute at most width children to the next frontier.
        values, tokens = scores.topk(width)
        cand = raw.unsqueeze(-1) + values.view(n, width, width)
        new_length = length + (~done).long()
        rank = cand / ((5 + new_length.unsqueeze(-1)) / 6).pow(alpha)
        picks = rank.flatten(1).topk(width).indices
        parent = picks // width
        token = tokens.view(n, -1).gather(1, picks)
        raw = cand.flatten(1).gather(1, picks)
        length = new_length.gather(1, parent)
        done = done.gather(1, parent) | token.eq(EOS)
        parents = (base + parent).flatten()
        for d in decoders:
            d.reorder(parents)
        ids = torch.cat((ids.index_select(0, parents), token.reshape(-1, 1)), dim=1)
        if done.all():
            break
    return ids[:, 1:].reshape(n, width, -1).cpu(), raw.cpu(), length.cpu()


def ngrams(text):
    words = tokenize(text).split()
    return [Counter(zip(*(words[i:] for i in range(k)))) for k in (1, 2, 3)]


def consensus(texts, scores, temperature=1.5):
    """Approximate minimum Bayes risk with expected 1/2/3-gram F1 on the final beam."""
    grams = [ngrams(s) for s in texts]
    probs = [math.exp((s-max(scores))/temperature) for s in scores]
    utility = [0.] * len(texts)
    for i, a in enumerate(grams):
        for j in range(i+1):
            b = grams[j]
            sim = 0.
            for x, y in zip(a, b):
                denom = x.total() + y.total()
                sim += (2 * (x & y).total() / denom if denom else 1.) / 3
            utility[i] += probs[j]*sim
            if i != j:
                utility[j] += probs[i]*sim
    return max(range(len(texts)), key=utility.__getitem__)


def rerank(beams, decode, methods):
    """All alternatives share the same pruned frontier. Never consult references."""
    ids, raw, lengths = (v.tolist() for v in beams)
    output = {key: [] for key in methods}
    for seqs, scores, size in zip(ids, raw, lengths, strict=True):
        texts = [decode(s[:n-1] if s[n-1] == EOS else s[:n]) for s, n in zip(seqs, size)]
        for key in methods:
            if key == "mbr":
                best = consensus(texts, scores)
            elif key in ("beam", "greedy"):
                best = 0
            else:
                penalty = float(key.removeprefix("lp"))
                best = max(range(len(seqs)), key=lambda j: scores[j]/((5+size[j])/6)**penalty)
            output[key].append(texts[best])
    return output
