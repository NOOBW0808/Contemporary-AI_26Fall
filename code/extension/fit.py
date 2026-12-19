"""Train compact Multi30k systems. Keep all weights and tokenizers in --work."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import sentencepiece as spm
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from models import Block, Transformer, MultiHeadAttention

PAD, UNK, BOS, EOS = range(4)
VOCAB = 6144


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def dataset(path):
    raw = load_from_disk(str(path.resolve()))
    sizes = {k: len(v) for k, v in raw.items()}
    if sizes != dict(train=29000, validation=1014, test=1000):
        raise ValueError(f"Original Multi30k splits required, got {sizes}")
    return raw


def pairs_hash(rows):
    return digest("".join(s + "\0" + t + "\n" for s, t in zip(rows["de"], rows["en"])).encode())


def tokenizer(train, work):
    work.mkdir(parents=True, exist_ok=True)
    path = work / "joint.model"
    identity = pairs_hash(train)
    if not path.exists():
        buf = io.BytesIO()
        lines = (s.lower() for pair in zip(train["de"], train["en"]) for s in pair)
        spm.SentencePieceTrainer.train(
            sentence_iterator=lines, model_writer=buf, vocab_size=VOCAB, model_type="bpe",
            pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, byte_fallback=True,
            character_coverage=1.0, normalization_rule_name="identity", num_threads=1,
            shuffle_input_sentence=False, minloglevel=2)
        save(work / "tokenizer.json", dict(train=identity, model=digest(buf.getvalue())))
        path.write_bytes(buf.getvalue())
    model = path.read_bytes()
    if read(work / "tokenizer.json") != dict(train=identity, model=digest(model)):
        raise ValueError("Training data or tokenizer changed. Use a fresh work directory.")
    return spm.SentencePieceProcessor(model_proto=model)


def encode(tok, texts):
    return [torch.tensor([BOS, *ids, EOS]) for ids in tok.encode([s.lower() for s in texts], num_threads=4)]


class FastAttention(MultiHeadAttention):
    """Same Q/K/V and output projections as the baseline, using fused training kernels."""
    def forward(self, query, key, value, pad, causal=False, *, capture=False):
        if capture:
            return super().forward(query, key, value, pad, causal, capture=True)

        def split(x):
            return x.view(x.size(0), x.size(1), self.heads, self.width).transpose(1, 2)

        # With right padding, every unpadded query sees only non-pad preceding tokens.
        mask = None if causal else ~pad[:, None, None, :]
        z = F.scaled_dot_product_attention(
            split(self.q(query)), split(self.k(key)), split(self.v(value)), attn_mask=mask,
            is_causal=causal, dropout_p=self.dropout.p if self.training else 0.)
        return self.out(z.transpose(1, 2).flatten(2))


class JointTransformer(Transformer):
    def __init__(self, dim=256, ff=768, layers=3, drop=.2):
        nn.Module.__init__(self)
        self.dim = dim
        self.src_emb = self.tgt_emb = nn.Embedding(VOCAB, dim, padding_idx=PAD)
        self.output = nn.Linear(dim, VOCAB, bias=False)
        self.output.weight = self.tgt_emb.weight
        self.drop = nn.Dropout(drop)
        angles = torch.arange(256)[:, None] * (10000. ** (-torch.arange(0, dim, 2) / dim))
        self.register_buffer("pe", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
        self.encoder = nn.ModuleList(Block(dim, 4, ff, drop) for _ in range(layers))
        self.decoder = nn.ModuleList(Block(dim, 4, ff, drop, True) for _ in range(layers))
        self.en_norm, self.de_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        for block in [*self.encoder, *self.decoder]:
            block.self_attn = FastAttention(dim, 4, .1)
            if block.cross_attn is not None:
                block.cross_attn = FastAttention(dim, 4, .1)
        for param in self.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        nn.init.normal_(self.src_emb.weight, std=dim ** -.5)


def batches(split, tok, device):
    x, y = [encode(tok, split[k]) for k in ("de", "en")]
    lengths = [(len(a), len(b)) for a, b in zip(x, y)]
    return pad_sequence(x, batch_first=True).to(device), pad_sequence(y, batch_first=True).to(device), lengths


def iterate(data, batch, seed):
    src, tgt, lengths = data
    order = list(range(len(lengths)))
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(order)
    # Sort inside random pools to reduce padding without fixing batch composition.
    groups = []
    for i in range(0, len(order), 16 * batch):
        pool = sorted(order[i:i+16*batch], key=lambda j: sum(lengths[j]))
        groups.extend(pool[j:j+batch] for j in range(0, len(pool), batch))
    if seed is not None:
        rng.shuffle(groups)
    index = torch.tensor([j for g in groups for j in g], device=src.device)
    offset = 0
    for g in groups:
        ids = index[offset:offset+len(g)]
        offset += len(g)
        a, b = map(max, zip(*(lengths[j] for j in g)))
        yield src.index_select(0, ids)[:, :a], tgt.index_select(0, ids)[:, :b], sum(lengths[j][1]-1 for j in g)


def epoch(net, data, cfg, e, opt=None):
    training = opt is not None
    net.train(training)
    device = next(net.parameters()).device
    total = torch.zeros(3, device=device)
    count = 0
    steps = math.ceil(len(data[2]) / cfg["batch"])
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for i, (src, tgt, n) in enumerate(iterate(data, cfg["batch"], cfg["seed"] + e if training else None)):
            if training:
                step = (e-1)*steps + i+1
                rate = cfg["peak"] * min(step/cfg["warmup"], math.sqrt(cfg["warmup"]/step))
                opt.param_groups[0]["lr"] = rate
                opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["bf16"]):
                logits = net(src, tgt[:, :-1]).flatten(0, 1)
                gold = tgt[:, 1:].reshape(-1)
                logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
                nll = F.nll_loss(logp, gold, ignore_index=PAD, reduction="sum")
                loss = nll
                if training:
                    smooth = -logp.mean(-1).masked_fill(gold.eq(PAD), 0).sum()
                    loss = (1-cfg["smoothing"])*nll + cfg["smoothing"]*smooth
            if training:
                (loss / n).backward()
                norm = nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                total[2] += norm
            total[0] += nll.detach()
            total[1] += loss.detach()
            count += n
    nll, loss, norms = total.tolist()
    if not all(map(math.isfinite, (nll, loss, norms))):
        raise FloatingPointError("Non-finite training statistics")
    return dict(nll=nll/count, objective=loss/count, tokens=count,
                grad_norm=norms/steps if training else None, seconds=time.perf_counter()-start)


def fit(cfg, folder, sets, device):
    seed = cfg["seed"]
    torch.manual_seed(seed)
    net = JointTransformer().to(device)
    cfg = dict(cfg, parameters=sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), betas=(.9, .98), weight_decay=.01, fused=device.type=="cuda")
    if (folder/"config.json").exists() and cfg != read(folder/"config.json"):
        raise ValueError("Run settings changed. Use another work directory.")
    save(folder/"config.json", cfg)
    last = folder/"last.pt"
    log = []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
        log = ck["history"]
        torch.set_rng_state(ck["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["gpu"])
        del ck
    print(folder, cfg, flush=True)
    for e in range(len(log)+1, cfg["epochs"]+1):
        train = epoch(net, sets[0], cfg, e, opt)
        valid = epoch(net, sets[1], cfg, e)
        log.append(dict(epoch=e, train=train, valid=valid, lr=opt.param_groups[0]["lr"]))
        print(f'{seed} {e:02d} train={train["nll"]:.4f} valid={valid["nll"]:.4f} '
              f'grad={train["grad_norm"]:.2f} time={train["seconds"]:.2f}s', flush=True)
        top = sorted(log, key=lambda row: row["valid"]["nll"])[:5]
        keep = {f'epoch{row["epoch"]}.pt' for row in top}
        if f"epoch{e}.pt" in keep:
            save(folder/f"epoch{e}.pt", net.state_dict())
        save(last, dict(net=net.state_dict(), optimizer=opt.state_dict(), history=log,
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if device.type=="cuda" else None))
        save(folder/"history.json", log)
        for p in folder.glob("epoch[0-9]*.pt"):
            if p.name not in keep:
                p.unlink()
    save(folder/"history.json", log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/multi30k")
    parser.add_argument("--work", type=Path, default=ROOT/"work/joint")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    raw = dataset(args.data)
    tok = tokenizer(raw["train"], args.work)
    sets = [batches(raw[k], tok, device) for k in ("train", "validation")]
    for seed in args.seeds:
        cfg = dict(seed=seed, batch=160, peak=.0015, warmup=800, epochs=args.epochs, smoothing=.1,
                   bf16=device.type=="cuda" and torch.cuda.is_bf16_supported(), torch=str(torch.__version__),
                   device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                   tokenizer=read(args.work/"tokenizer.json"), validation=pairs_hash(raw["validation"]),
                   source=digest(Path(__file__).read_bytes() + (ROOT/"code/models.py").read_bytes()))
        fit(cfg, args.work/f"s{seed}", sets, device)


if __name__ == "__main__":
    main()
