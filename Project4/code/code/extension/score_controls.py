"""Evaluate locked checkpoints; test decoding uses greedy search for every architecture."""
import argparse
from pathlib import Path
import time
import platform
from importlib.metadata import version
import torch
from torch.nn.utils.rnn import pad_sequence
from controls import build, corpus, encoding, options, source, PLAN
from fit import ROOT, dataset, pairs_hash, digest, save, read, encode
from data import metrics
from evaluate import lexical, store_predictions


def inputs(split, codec):
    if isinstance(codec, tuple):
        return [codec[0].encode(s) for s in split["de"]], codec[1].decode
    return encode(codec,split["de"]), codec.decode


@torch.inference_mode()
def generate(model, split, codec, device):
    x, decode = inputs(split, codec)
    result = []
    start = time.perf_counter()
    for i in range(0,len(x),64):
        src = pad_sequence(x[i:i+64],batch_first=True).to(device)
        pred, _ = model.generate(src,max_len=60)
        result.extend(decode(row[:row.index(3)] if 3 in row else row) for row in pred.tolist())
    return result, time.perf_counter()-start


@torch.inference_mode()
def probe(model, split, codec, device):
    rows = []
    for start in range(0,len(split),32):
        part = split[start:start+32]
        src, tgt = [pad_sequence([v.encode(s) for s in part[k]], batch_first=True).to(device)
                    for v, k in zip(codec,("de","en"))]
        memory, init = model.encode(src)
        y, _ = model.dec(model.tgt_emb(tgt[:,:-1]),init)
        ctx, weights = model.attn(y,memory,src.eq(0))
        gold = tgt[:,1:]
        valid = gold.ge(4)
        def nll(c):
            fused = torch.tanh(model.combine(torch.cat([y,c],-1)))
            logits = model.output(torch.tanh(model.projection(fused)))
            return -logits.log_softmax(-1).gather(-1,gold.unsqueeze(-1)).squeeze(-1)
        normal = nll(ctx)
        zero = nll(torch.zeros_like(ctx))
        peak = weights.argmax(-1)
        edge = peak.eq(0) | src.gather(1,peak).eq(3)
        entropy = -(weights*weights.clamp_min(1e-12).log()).sum(-1)/src.ne(0).sum(1,keepdim=True).log()
        stats = torch.stack([valid.sum(1), (edge & valid).sum(1), (entropy*valid).sum(1),
                             (normal*valid).sum(1), ((zero-normal)*valid).sum(1)],1)
        rows.extend(stats.cpu().tolist())
    totals = [sum(col) for col in zip(*rows)]
    return dict(positions=int(totals[0]),boundary=totals[1]/totals[0],entropy=totals[2]/totals[0],
                nll=totals[3]/totals[0],zero_delta=totals[4]/totals[0],rows=rows)


def lock(folder, raw):
    cfg = read(folder/"config.json")
    history = read(folder/"history.json")
    selection = read(folder/"selected.json")
    if cfg["source"]!=source() or cfg["training"]!=pairs_hash(raw["train"]) or cfg["validation"]!=pairs_hash(raw["validation"]):
        raise RuntimeError("Source or data mismatch")
    if len(history)!=cfg["epochs"] or selection["epoch"]!=min(history,key=lambda r:r["valid"]["nll"])["epoch"]:
        raise RuntimeError("Invalid selection")
    if digest((folder/"best.pt").read_bytes())!=selection["weights"]:
        raise RuntimeError("Invalid checkpoint")
    return dict(config=cfg, history=history, selected=selection)


def evaluate(a, raw):
    codecs = corpus(raw,a.work)
    locked = {f"{name}_{s}":lock(a.work/f"{name}_{s}",raw) for s in a.seeds for name in a.models}
    for key,meta in locked.items():
        cfg = meta["config"]
        if key!=f'{cfg["name"]}_{cfg["seed"]}' or cfg["tokenizer"]!=read(a.work/"pieces/tokenizer.json"):
            raise ValueError(key)
        folder = a.out/key
        if (folder/"lock.json").exists() and read(folder/"lock.json")!=meta:
            raise RuntimeError(f"Use a new output folder for {key}")
        save(folder/"lock.json",meta)
    for key,meta in locked.items():
        folder = a.out/key
        cfg = meta["config"]
        codec = codecs[cfg["codec"]]
        net = build(cfg["name"],cfg["sizes"])
        net.load_state_dict(torch.load(a.work/key/"best.pt",map_location="cpu",weights_only=True))
        net.to(a.device).eval()
        scores = dict(source=digest(Path(__file__).read_bytes()),decoding="greedy",limit=60,batch=64)
        if cfg["name"].startswith("luong"):
            save(folder/"attention.json",probe(net,raw["validation"],codec,a.device))
        for split in ["validation","test"]:
            data = raw[split]
            hyp, seconds = generate(net,data,codec,a.device)
            store_predictions(folder/f"{split}.json",data,hyp)
            scores[split] = dict(pairs=pairs_hash(data),seconds=seconds,
                                 scores=lexical(hyp,data["en"]),original=metrics(hyp,data["en"]))
        save(folder/"scores.json",scores)
        print(key,meta["selected"]["epoch"],[round(scores[k]["scores"]["BLEU-4"],3)
              for k in ("validation","test")],flush=True)
        del net
    save(a.out/"runtime.json",dict(python=platform.python_version(),torch=str(torch.__version__),
         device=str(a.device),packages={k:version(k) for k in ["datasets","sentencepiece","nltk","sacrebleu"]}))


def semantic(a,raw):
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="microsoft/deberta-large-mnli",lang="en",device=str(a.device))
    refs = list(raw["test"]["en"])
    for seed in a.seeds:
        for name in a.models:
            folder = a.out/f"{name}_{seed}"
            scores = read(folder/"scores.json")["test"]
            hyps = [r["prediction"] for r in read(folder/"test.json")]
            if scores["scores"]!=lexical(hyps,refs):
                raise RuntimeError(folder)
            _,_,f1 = scorer.score(hyps,refs)
            save(folder/"semantic.json",dict(signature=scorer.hash,mean=f1.mean().item(),f1=f1.tolist(),
                 version=version("bert-score"),transformers=version("transformers")))
            print(folder.name, f1.mean().item(),flush=True)


if __name__=="__main__":
    p = options()
    p.add_argument("stage",choices=["generate","semantic"])
    p.add_argument("--out",type=Path,default=ROOT/"work/control_results")
    a = p.parse_args()
    torch.set_num_threads(4)
    (evaluate if a.stage=="generate" else semantic)(a,dataset(a.data))
