"""Paired controls. No test data are consumed here. Run from Project4."""
import argparse
import copy
import math
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from fit import ROOT, VOCAB, JointTransformer, FastAttention, dataset, digest, pairs_hash, tokenizer, batches, epoch, read, save
from data import SPECIAL, Vocab, tokens
from models import Block, Transformer, RNN

PLAN = ("luong_raw", "luong_scaled", "gru", "lstm", "pre", "post",
        "bpe", "word", "unshared", "unsmoothed", "large")
DEFAULT = ROOT / "work/controls"


class PostBlock(Block):
    def forward(self, x, pad, memory=None, src_pad=None, *, capture=False):
        y = self.self_attn(x, x, x, pad, causal=memory is not None)
        x = self.norms[0](x + self.drop(y))
        if memory is not None:
            y = self.cross_attn(x, memory, memory, src_pad, capture=capture)
            x = self.norms[1](x + self.drop(y))
        return self.norms[-1](x + self.drop(self.ffn(x)))


class CellModel(RNN):
    def __init__(self, sv, tv, name):
        width = {"gru": 480, "lstm": 416}.get(name, 224)
        dim = 128 if name.startswith("luong") else 192
        super().__init__(sv, tv, "luong" if name.startswith("luong") else "rnn", dim, width)
        self.lstm = name == "lstm"
        if self.lstm:
            self.enc = nn.LSTM(dim, width, batch_first=True)
            self.dec = nn.LSTM(dim, width, batch_first=True)
        if name == "luong_scaled":
            self.attn.register_forward_pre_hook(self.scale_query)

    @staticmethod
    def scale_query(module, args):
        query, memory, pad = args
        return query * (query.shape[-1] ** -.5), memory, pad

    def encode(self, src):
        if not self.lstm:
            # A unidirectional GRU's valid positions are independent of right padding.
            memory, _ = self.enc(self.drop(self.src_emb(src)))
            last = memory[torch.arange(len(src), device=src.device), src.ne(0).sum(1)-1]
            return memory, torch.tanh(self.bridge(last))[None]
        packed = pack_padded_sequence(self.drop(self.src_emb(src)), src.ne(0).sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h, c) = self.enc(packed)
        return None, (self.bridge(h).tanh(), c)


def build(name, sizes):
    if name in ("gru", "lstm", "luong_raw", "luong_scaled"):
        return CellModel(*sizes, name)
    if name in ("pre", "post"):
        net = Transformer(*sizes, dim=192, hidden=896)
        for layer in [*net.encoder, *net.decoder]:
            if name == "post":
                layer.__class__ = PostBlock
            # Use the same projections and dropout in both normalization variants.
            for attn in (layer.self_attn, layer.cross_attn):
                if attn is not None:
                    attn.__class__ = FastAttention
        return net
    if name not in PLAN:
        raise ValueError(name)
    net = JointTransformer(ff=1024, layers=4) if name == "large" else JointTransformer()
    if name == "unshared":
        # Same initial values, three independent parameter tensors thereafter.
        net.tgt_emb = copy.deepcopy(net.src_emb)
        net.output.weight = nn.Parameter(net.src_emb.weight.detach().clone())
    return net


def source():
    return digest(b"".join(p.read_bytes() for p in [
        Path(__file__), Path(__file__).with_name("fit.py"), ROOT/"code/models.py", ROOT/"code/data.py"]))


def corpus(raw, work):
    train = raw["train"]
    vocabs = tuple(Vocab(train[k]) for k in ("de", "en"))
    counts = Counter(t for pair in zip(train["de"], train["en"]) for s in pair for t in tokens(s))
    word = Vocab(words=SPECIAL + [w for w, _ in counts.most_common(VOCAB-4)])
    assert len(word) == VOCAB
    return {"separate": vocabs, "word": (word, word), "bpe": tokenizer(train, work/"pieces")}


def encoding(name):
    if name in PLAN[:6]:
        return "separate"
    return "word" if name == "word" else "bpe"


def prepare(split, codec, device):
    if not isinstance(codec, tuple):
        return batches(split, codec, device)
    x, y = [[v.encode(s) for s in split[k]] for k, v in zip(("de", "en"), codec)]
    lengths = [(len(a), len(b)) for a, b in zip(x, y)]
    return pad_sequence(x, batch_first=True).to(device), pad_sequence(y, batch_first=True).to(device), lengths


def train(name, seed, data, cfg, work, device):
    folder = work/f"{name}_{seed}"
    torch.manual_seed(seed)
    net = build(name, cfg["sizes"]).to(device)
    cfg = dict(cfg, name=name, seed=seed, codec=encoding(name),
               parameters=sum(p.numel() for p in net.parameters()),
               smoothing=0. if name == "unsmoothed" else .1)
    path = folder/"state.pt"
    if (folder/"config.json").exists() and read(folder/"config.json") != cfg:
        raise RuntimeError(f"Configuration changed in {folder}, select a new work directory")
    save(folder/"config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), betas=(.9, .98), weight_decay=.01, fused=device.type=="cuda")
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["gpu"])
        history = ck["history"]
        del ck
    print(folder, cfg["parameters"], flush=True)
    for e in range(len(history)+1, cfg["epochs"]+1):
        tr = epoch(net, data[0], cfg, e, opt)
        va = epoch(net, data[1], cfg, e)
        if not history or va["nll"] < min(x["valid"]["nll"] for x in history):
            save(folder/"best.pt", net.state_dict())
        history.append(dict(epoch=e, train=tr, valid=va, lr=opt.param_groups[0]["lr"]))
        save(path, dict(model=net.state_dict(), optimizer=opt.state_dict(), history=history,
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if device.type=="cuda" else None))
        save(folder/"history.json", history)
        print(name, seed, e, round(tr["nll"],4), round(va["nll"],4), round(tr["seconds"],2), flush=True)
    save(folder/"history.json", history)
    save(folder/"selected.json", dict(epoch=min(history,key=lambda r:r["valid"]["nll"])["epoch"],
                                      weights=digest((folder/"best.pt").read_bytes())))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"data/multi30k")
    p.add_argument("--work", type=Path, default=DEFAULT)
    p.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", nargs="+", choices=PLAN, default=list(PLAN))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    return p


def main():
    p = options()
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    torch.set_num_threads(4)
    raw = dataset(a.data)
    codecs = corpus(raw, a.work)
    cfg = dict(epochs=a.epochs, batch=256, peak=.0015, warmup=300,
               sizes=list(map(len, codecs["separate"])), source=source(),
               bf16=a.device.type=="cuda" and torch.cuda.is_bf16_supported(),
               training=pairs_hash(raw["train"]), validation=pairs_hash(raw["validation"]),
               device=torch.cuda.get_device_name(a.device) if a.device.type=="cuda" else "cpu",
               torch=str(torch.__version__), tokenizer=read(a.work/"pieces/tokenizer.json"))
    cache = {}
    for seed in a.seeds:
        for name in a.models:
            kind = encoding(name)
            if kind not in cache:
                cache[kind] = [prepare(raw[k], codecs[kind], a.device) for k in ("train","validation")]
            train(name, seed, cache[kind], cfg, a.work, a.device)


if __name__ == "__main__":
    main()
