"""Freeze validation selections, greedily decode, and audit paired architecture trials."""
import argparse
import csv
import math
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import torch

from audit import aligned, check_values, paired, write_table
from evaluate import lexical, store_predictions, translate
from factor_train import ARMS, SHAPES, WORK, build, fingerprint
from fit import ROOT, batches, dataset, digest, encode, iterate, pairs_hash, read, save, tokenizer
from layout import METRICS
from score_controls import generate

SEEDS = (42, 43, 44)
BERT = "microsoft/deberta-large-mnli"


def validate_run(meta, arm, seed, raw, tok_info):
    cfg, hist = meta["config"], meta["history"]
    budget = (20, 256, 300, 1) if arm in SHAPES else (40, 160, 800, 5)
    assert (cfg["epochs"], cfg["batch"], cfg["warmup"], cfg["keep"]) == budget
    assert (cfg["arm"], cfg["seed"], cfg["peak"], cfg["smoothing"]) == (arm, seed, .0015, .1)
    assert cfg["shape"] == (list(SHAPES[arm]) if arm in SHAPES else None)
    assert cfg["tokenizer"] == tok_info and cfg["source"] == fingerprint()
    assert cfg["training"] == pairs_hash(raw["train"]) == tok_info["train"]
    assert cfg["validation"] == pairs_hash(raw["validation"])
    assert [r["epoch"] for r in hist] == list(range(1, cfg["epochs"] + 1))
    assert all(math.isfinite(r[k]["nll"]) for r in hist for k in ("train", "valid"))
    top = sorted(hist, key=lambda r: r["valid"]["nll"])[:cfg["keep"]]
    assert list(meta["selection"]) == [str(r["epoch"]) for r in top]
    assert all(len(bytes.fromhex(h)) == 32 for h in meta["selection"].values())


def load_model(folder, meta, device):
    model = build(meta["config"]["arm"])
    assert sum(p.numel() for p in model.parameters()) == meta["config"]["parameters"]
    avg = {}
    for i, (epoch, sha) in enumerate(meta["selection"].items()):
        path = folder / f"epoch{epoch}.pt"
        if digest(path.read_bytes()) != sha:
            raise ValueError(f"Invalid checkpoint {path}")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if i == 0:
            # Clone aliases so the shared embedding is averaged just once per entry.
            avg = {k: v.clone() for k, v in weights.items()}
        else:
            for k, v in weights.items():
                avg[k].lerp_(v, 1 / (i + 1))
    model.load_state_dict(avg)
    return model.to(device).eval()


@torch.inference_mode()
def valid_loss(model, data, cut=False):
    total, count = 0., 0
    for src, tgt, n in iterate(data, 64, None):
        logits = model(src, tgt[:, :-1], **({"feed": False} if cut else {}))
        total += torch.nn.functional.cross_entropy(logits.flatten(0, 1), tgt[:, 1:].flatten(),
                                                    ignore_index=0, reduction="sum").double()
        count += n
    return total.item() / count


def decode(args, raw):
    tok = tokenizer(raw["train"], args.work)
    valid = batches(raw["validation"], tok, args.device)
    for arm, seed in args.runs:
        key = f"{arm}_{seed}"
        src, out = args.work / key, args.out / key
        meta = {k: read(src / f"{k}.json") for k in ("config", "history", "selection")}
        validate_run(meta, arm, seed, raw, read(args.work / "tokenizer.json"))
        if (out / "run.json").exists() and read(out / "run.json") != meta:
            raise ValueError(f"Different training run in {out}")
        save(out / "run.json", meta)
        model = load_model(src, meta, args.device)
        scores = dict(valid_nll=valid_loss(model, valid), decoding="greedy",
                      limit=60 if arm in SHAPES else 64, device=str(args.device),
                      sacrebleu=version("sacrebleu"), torch=str(torch.__version__))
        if arm == "on":
            scores["cut_nll"] = valid_loss(model, valid, cut=True)
        for split in ("validation", "test"):
            data = raw[split]
            if arm in SHAPES:
                hyp = generate(model, data, tok, args.device)[0]
            else:
                hyp = translate([model], encode(tok, data["de"]), tok.decode, ["greedy"])[0]["greedy"]
            store_predictions(out / f"{split}.json", data, hyp)
            scores[split] = lexical(hyp, data["en"])
        save(out / "scores.json", scores)
        print(key, scores["valid_nll"], scores["test"]["BLEU-4"], flush=True)
        del model

def predictions(folder, split, data):
    hashes = [digest((s + "\0" + r).encode()) for s, r in zip(data["de"], data["en"], strict=True)]
    return aligned(folder / f"{split}.json", hashes)


def semantic(args, raw):
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=BERT, lang="en", device=str(args.device))
    refs = list(raw["test"]["en"])
    for arm, seed in args.runs:
        folder = args.out / f"{arm}_{seed}"
        hyp = predictions(folder, "test", raw["test"])
        check_values(read(folder / "scores.json")["test"], lexical(hyp, refs))
        _, _, f1 = scorer.score(hyp, refs)
        save(folder / "semantic.json", dict(signature=scorer.hash, f1=f1.tolist(),
             test=digest((folder / "test.json").read_bytes()), transformers=version("transformers"),
             version=version("bert-score")))
        print(folder.name, f1.mean().item(), flush=True)


def contrasts(groups, refs):
    pairs = [("deep", "base"), ("wide", "base"), ("both", "wide"), ("both", "deep"),
             ("both", "base"), ("on", "off")]
    # For each shared resample: difference of sums = twice the difference of the two pooled means.
    groups = dict(groups, corners=groups["both"] + groups["base"], singles=groups["deep"] + groups["wide"])
    results = paired(groups, refs, pairs + [("corners", "singles")])
    ci = results["comparisons"]
    ci["interaction (both - wide) - (deep - base)"] = {
        k: 2 * v for k, v in ci.pop("corners minus singles").items()}
    return results


def summarize(args, raw):
    groups = {arm: [] for arm in ARMS}
    rows, averages = [], []
    first = read(args.out / "base_42/run.json")["config"]
    env = None
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            folder = args.out / f"{arm}_{seed}"
            meta = read(folder / "run.json")
            cfg = meta["config"]
            validate_run(meta, arm, seed, raw, first["tokenizer"])
            assert all(cfg[k] == first[k] for k in ("torch", "bf16", "device"))
            assert cfg["parameters"] == sum(p.numel() for p in build(arm).parameters())
            scores = read(folder / "scores.json")
            assert scores["decoding"] == "greedy" and scores["limit"] == (60 if arm in SHAPES else 64)
            assert math.isfinite(scores["valid_nll"]) and scores["valid_nll"] > 0
            assert ("cut_nll" in scores) == (arm == "on")
            if arm == "on":
                assert math.isfinite(scores["cut_nll"]) and scores["cut_nll"] > 0
            for split in ("validation", "test"):
                hyp = predictions(folder, split, raw[split])
                check_values(scores[split], lexical(hyp, raw[split]["en"]))
            groups[arm].append(hyp)
            sem = read(folder / "semantic.json")
            assert BERT in sem["signature"] and len(sem["f1"]) == len(raw["test"])
            assert sem["test"] == digest((folder / "test.json").read_bytes())
            versions = (scores["device"], scores["sacrebleu"], scores["torch"],
                        sem["signature"], sem["transformers"], sem["version"])
            if env is None:
                env = versions
            assert env == versions
            runs.append(dict(arm=arm, seed=seed, parameters=cfg["parameters"],
                             epochs=" ".join(meta["selection"]), valid_nll=scores["valid_nll"],
                             cut_nll=scores.get("cut_nll", ""), valid_bleu4=scores["validation"]["BLEU-4"],
                             **scores["test"], **{"BERTScore-F1": mean(sem["f1"])}))
        rows.extend(runs)
        fields = ("valid_nll", "valid_bleu4", *METRICS, "repeated_3gram")
        averages.append(dict(arm=arm, parameters=runs[0]["parameters"],
                             **{k: mean(r[k] for r in runs) for k in fields},
                             bleu4_sd=stdev(r["BLEU-4"] for r in runs)))
    ci = contrasts(groups, list(raw["test"]["en"]))
    if args.stage == "verify":
        for name, data in (("runs", rows), ("averages", averages)):
            with (args.out / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
                for exp, got in zip(data, csv.DictReader(f), strict=True):
                    check_values({k: v if isinstance(v, float) else str(v) for k, v in exp.items()},
                                 {k: float(v) if isinstance(exp[k], float) else v for k, v in got.items()})
        check_values(read(args.out / "paired.json"), ci)
        print("Verified all 18 runs and 7 paired comparisons.")
    else:
        write_table(args.out / "runs.csv", rows)
        write_table(args.out / "averages.csv", averages)
        save(args.out / "paired.json", ci)
        print(averages, ci)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["decode", "semantic", "summarize", "verify"])
    p.add_argument("--data", type=Path, default=ROOT / "data/multi30k")
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", type=torch.device, default="cuda")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    if args.out is None:
        args.out = ROOT / "results/factors" if args.stage == "verify" else args.work / "results"
    args.runs = [(a, s) for s in args.seeds for a in args.arms]
    torch.set_num_threads(4)
    {"decode": decode, "semantic": semantic, "summarize": summarize,
     "verify": summarize}[args.stage](args, dataset(args.data))
