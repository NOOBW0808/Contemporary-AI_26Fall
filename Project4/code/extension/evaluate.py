"""Train-free validation, selection and independent scoring for the extension."""
import argparse
import gc
import json
from pathlib import Path
from statistics import mean
import time

import torch
from torch.nn.utils.rnn import pad_sequence
from sacrebleu.metrics import BLEU

from fit import (ROOT, JointTransformer, dataset, digest, encode, pairs_hash, read, save, tokenizer)
from search import search, rerank, tokenize
from data import Vocab, metrics
from models import make_model

SEEDS = (42, 43, 44)
POLICIES = ("beam", "lp0.6", "lp1.4", "mbr")
WIDTH = 8
BATCH = 64
LIMIT = 64


def lexical(hyp, refs):
    if not len(hyp) == len(refs) or not hyp:
        raise ValueError("Predictions and references must be aligned")
    a, b = [[s.lower() for s in texts] for texts in (hyp, refs)]
    scores = {f"BLEU-{k}": BLEU(max_ngram_order=k, tokenize="13a", smooth_method="exp")
              .corpus_score(a, [b]).score for k in (1, 2, 4)}
    rouge, repeat = [], 0
    for p, r in zip(a, b):
        x, y = tokenize(p).split(), tokenize(r).split()
        trigrams = list(zip(x, x[1:], x[2:]))
        repeat += int(len(set(trigrams)) < len(trigrams))
        prev = [0]*(len(y)+1)
        for w in x:
            nxt = [0]
            for i, v in enumerate(y):
                nxt.append(prev[i]+1 if w == v else max(prev[i+1], nxt[-1]))
            prev = nxt
        rouge.append(200*prev[-1]/max(1, len(x)+len(y)))
    return dict(scores, **{"ROUGE-L": mean(rouge)}, repeated_3gram=repeat,
                unk_sentences=sum("<unk>" in s for s in a),
                length_ratio=sum(len(tokenize(s).split()) for s in a)/sum(len(tokenize(s).split()) for s in b))


def source_hash():
    files = [Path(__file__), Path(__file__).with_name("search.py"), Path(__file__).with_name("fit.py"),
             ROOT/"code/models.py", ROOT/"code/data.py"]
    return digest(b"".join(p.read_bytes() for p in files))


def joint_model(work, seed, mode, device, valid_hash):
    folder = work/f"s{seed}"
    cfg, log = read(folder/"config.json"), read(folder/"history.json")
    if cfg["seed"] != seed or cfg["validation"] != valid_hash or cfg["tokenizer"] != read(work/"tokenizer.json"):
        raise ValueError("Run and corpus differ")
    if cfg["source"] != digest(Path(__file__).with_name("fit.py").read_bytes() + (ROOT/"code/models.py").read_bytes()):
        raise ValueError("Training code differs from the saved run")
    if len(log) != cfg["epochs"] or len(log) < 5:
        raise ValueError("Training not finished")
    top = sorted(log, key=lambda r: r["valid"]["nll"])[:1 if mode == "best" else 5]
    net = JointTransformer()
    files = {}
    for i, row in enumerate(top):
        path = folder/f'epoch{row["epoch"]}.pt'
        files[path.name] = digest(path.read_bytes())
        params = torch.load(path, map_location="cpu", weights_only=True)
        if i == 0:
            result = {k: v.clone() for k, v in params.items()}
        else:
            for k, v in params.items():
                result[k].lerp_(v, 1/(i+1))
    net.load_state_dict(result)
    return net.to(device).eval(), dict(config=cfg, history=log, checkpoints=files)


def word_model(base, name, seed, device, vocabs):
    paths = read(base/"selected_runs.json")[name]
    folder = next(base/Path(p).name for p in paths if Path(p).name.endswith(f"seed{seed}"))
    cfg = read(folder/"config.json")
    if (cfg["model"], cfg["seed"]) != (name, seed):
        raise ValueError(folder)
    src, tgt = vocabs
    if read(folder/"vocab.json") != dict(source=src.words, target=tgt.words):
        raise ValueError("Word vocabularies do not match")
    net = make_model(name, len(src), len(tgt), cfg["hidden"], cfg["dropout"])
    net.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval(), dict(config=cfg, checkpoints={"best.pt": digest((folder/"best.pt").read_bytes())})


def translate(nets, encoded, decode, policies, cached=True):
    width = 1 if policies == ["greedy"] else WIDTH
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    device = next(nets[0].parameters()).device
    results = {p: [None]*len(order) for p in policies}
    start = time.perf_counter()
    for i in range(0, len(order), BATCH):
        ix = order[i:i+BATCH]
        src = pad_sequence([encoded[j] for j in ix], batch_first=True).to(device)
        frontier = search(nets, src, width, LIMIT, cached=cached)
        for p, texts in rerank(frontier, decode, policies).items():
            for j, s in zip(ix, texts, strict=True):
                results[p][j] = s
    return results, time.perf_counter()-start


def store_predictions(path, rows, hyp):
    records = [dict(index=i, pair_sha256=digest((s+"\0"+r).encode()), prediction=h)
               for i, (s, r, h) in enumerate(zip(rows["de"], rows["en"], hyp, strict=True))]
    save(path, records)


def inputs(rows, tok, vocabs, family):
    if family == "joint":
        return encode(tok, rows["de"]), tok.decode
    return [vocabs[0].encode(s) for s in rows["de"]], vocabs[1].decode


def load_group(a, family, seeds, mode, vocabs, valid_hash):
    members = [joint_model(a.work, seed, mode, a.device, valid_hash) if family == "joint"
               else word_model(a.base, family, seed, a.device, vocabs) for seed in seeds]
    nets, metadata = zip(*members)
    return nets, metadata


def validate(a, raw, tok, vocabs, family, seeds, mode):
    split = raw["validation"]
    name = f"{family}_{mode}_" + "_".join(map(str, seeds))
    folder = a.out/"validation"/name
    encoded, decode = inputs(split, tok, vocabs, family)
    nets, meta = load_group(a, family, seeds, mode, vocabs, pairs_hash(split))
    spec = dict(source=source_hash(), family=family, seeds=list(seeds), mode=mode,
                weights=[m["checkpoints"] for m in meta], validation=pairs_hash(split))
    if (folder/"scores.json").exists():
        old = read(folder/"scores.json")
        if old["spec"] != spec:
            raise ValueError(f"Incompatible validation cache in {folder}")
        return old
    for seed, data in zip(seeds, meta):
        save(a.out/"training"/f"{family}_{seed}.json", dict(config=data["config"], history=data.get("history")))
    scores, seconds = {}, {}
    for policies in [["greedy"], list(POLICIES)]:
        predictions, elapsed = translate(nets, encoded, decode, policies)
        seconds[policies[0]] = elapsed
        for key, texts in predictions.items():
            store_predictions(folder/f"{key}.json", split, texts)
            scores[key] = lexical(texts, split["en"])
        print(name, {k: round(scores[k]["BLEU-4"], 3) for k in policies}, round(elapsed, 1), flush=True)
    result = dict(spec=spec, scores=scores, seconds=seconds)
    save(folder/"scores.json", result)
    return result


def choose(entries):
    grouped = {}
    for row in entries:
        for policy, score in row["scores"].items():
            key = (row["spec"]["mode"], policy)
            grouped.setdefault(key, []).append(score["BLEU-4"])
    table = [dict(mode=m, policy=p, validation_bleu4=mean(v), n=len(v)) for (m, p), v in grouped.items()]
    return max(table, key=lambda x: x["validation_bleu4"])


def freeze(a, raw, tok, vocabs):
    systems = {}
    for family in ["joint", "transformer", "rnn_attention"]:
        modes = ["best", "avg5"] if family == "joint" else ["original"]
        records = [validate(a, raw, tok, vocabs, family, [seed], mode) for seed in SEEDS for mode in modes]
        win = choose(records)
        for seed in SEEDS:
            systems[f"{family}_{seed}"] = dict(family=family, seeds=[seed], **win)
    mode = systems["joint_42"]["mode"]
    ensemble = validate(a, raw, tok, vocabs, "joint", SEEDS, mode)
    systems["ensemble"] = dict(family="joint", seeds=list(SEEDS), **choose([ensemble]))
    selection = dict(systems=systems, source=source_hash(), validation=pairs_hash(raw["validation"]),
                     training=pairs_hash(raw["train"]), beam=WIDTH, limit=LIMIT, batch_size=BATCH)
    path = a.out/"selection.json"
    if path.exists() and read(path) != selection:
        raise ValueError("Frozen selection changed. Use a fresh output directory.")
    save(path, selection)
    print(systems, flush=True)


def test(a, raw, tok, vocabs):
    path = a.out/"selection.json"
    frozen = read(path)
    if (frozen["source"] != source_hash() or frozen["validation"] != pairs_hash(raw["validation"])
            or frozen["training"] != pairs_hash(raw["train"])):
        raise ValueError("Frozen selection does not match the current code or data")
    results = {}
    split = raw["test"]
    for name, entry in frozen["systems"].items():
        family, seeds, mode, policy = (entry[k] for k in ("family", "seeds", "mode", "policy"))
        source = a.out/"validation"/(f"{family}_{mode}_" + "_".join(map(str, seeds)))/"scores.json"
        nets, meta = load_group(a, family, seeds, mode, vocabs, frozen["validation"])
        if read(source)["spec"]["weights"] != [m["checkpoints"] for m in meta]:
            raise ValueError("Validation and test weights differ")
        encoded, decode = inputs(split, tok, vocabs, family)
        predictions, elapsed = translate(nets, encoded, decode, [policy])
        texts = predictions[policy]
        store_predictions(a.out/"test"/f"{name}.json", split, texts)
        results[name] = dict(parameters=sum(p.numel() for net in nets for p in net.parameters()),
                             seconds=elapsed, scores=lexical(texts, split["en"]),
                             original_protocol=metrics(texts, split["en"]))
        print(name, results[name]["scores"], flush=True)
        del nets
    gc.collect()
    if a.device.type == "cuda":
        torch.cuda.empty_cache()
    save(a.out/"lexical.json", dict(selection=digest(path.read_bytes()), systems=results))


def semantic(a, raw):
    from bert_score import BERTScorer
    result = read(a.out/"lexical.json")
    if result["selection"] != digest((a.out/"selection.json").read_bytes()):
        raise ValueError("Selection changed")
    scorer = BERTScorer(model_type="microsoft/deberta-large-mnli", lang="en", device=str(a.device))
    refs = list(raw["test"]["en"])
    for name, row in result["systems"].items():
        texts = [r["prediction"] for r in read(a.out/"test"/f"{name}.json")]
        if lexical(texts, refs) != row["scores"]:
            raise ValueError(name)
        _, _, f1 = scorer.score(texts, refs)
        row["scores"]["BERTScore-F1"] = f1.mean().item()
        print(name, row["scores"]["BERTScore-F1"], flush=True)
        save(a.out/"bert"/f"{name}.json", f1.tolist())
    result.update(bert_signature=scorer.hash, samples=len(refs), test=pairs_hash(raw["test"]))
    save(a.out/"test.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["joint", "word", "freeze", "test", "semantic", "all"])
    p.add_argument("--data", type=Path, default=ROOT/"data/multi30k")
    p.add_argument("--work", type=Path, default=ROOT/"work/joint")
    p.add_argument("--base", type=Path, default=ROOT/"work/full")
    p.add_argument("--out", type=Path, default=ROOT/"work/evaluation")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--device", type=torch.device, default=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    a = p.parse_args()
    torch.set_num_threads(5)
    raw = dataset(a.data)
    if a.stage == "semantic":
        return semantic(a, raw)
    tok = tokenizer(raw["train"], a.work)
    vocabs = tuple(Vocab(raw["train"][k]) for k in ("de", "en"))
    if a.stage in ("joint", "word"):
        for seed in a.seeds:
            if a.stage == "joint":
                for mode in ["best", "avg5"]:
                    validate(a, raw, tok, vocabs, "joint", [seed], mode)
            else:
                for family in ["transformer", "rnn_attention"]:
                    validate(a, raw, tok, vocabs, family, [seed], "original")
    if a.stage in ("freeze", "all"):
        freeze(a, raw, tok, vocabs)
    if a.stage in ("test", "all"):
        test(a, raw, tok, vocabs)
    if a.stage == "all":
        semantic(a, raw)


if __name__ == "__main__":
    main()
