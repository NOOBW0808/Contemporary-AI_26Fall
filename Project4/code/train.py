"""Train, tune and compare Multi30k models; see README for reproducible commands."""
import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

from data import bertscore, load_data, loaders, metrics, write_json
from models import CORE, MODELS, PROBES, make_model, matched_hidden


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def epoch(model, batches, device, optimizer=None, smoothing=0.):
    model.train(optimizer is not None)
    total, nll_total, count = 0., 0., 0
    for source, target, *_ in batches:
        source, target = source.to(device), target.to(device)
        # Prefix excludes the final token; labels exclude BOS. No current/future target leaks.
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(source, target[:, :-1])
            labels = target[:, 1:]
            n = labels.ne(0).sum()
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                   ignore_index=0, reduction="sum", label_smoothing=smoothing)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss / n).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        total += loss.item()
        nll_total += nn.functional.cross_entropy(logits.detach().flatten(0, 1), labels.flatten(),
                     ignore_index=0, reduction="sum").item() if smoothing else loss.item()
        count += n.item()
    return total / count, nll_total / count


@torch.no_grad()
def predict(model, batches, vocab, device, max_len):
    model.eval()
    predictions, references, sources, attention = [], [], [], None
    for x, _, refs, texts in batches:
        ids, weights = model.generate(x.to(device), max_len)
        predictions.extend(vocab.decode(row.tolist()) for row in ids.cpu())
        references.extend(refs)
        sources.extend(texts)
        if attention is None and weights is not None:
            attention = (x[0].tolist(), ids[0].cpu().tolist(), weights[0].cpu())
    return predictions, references, sources, attention


def plots(history, path, attention=None, source=None, target=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
    ax.plot([r["epoch"] for r in history], [r["valid_loss"] for r in history], label="validation")
    ax.set(xlabel="epoch", ylabel="cross entropy (nats/token)")
    ax.legend(); fig.tight_layout(); fig.savefig(path / "loss.png", dpi=160); plt.close(fig)
    if attention is not None:
        x, y, weights = attention
        nx = next((i for i, t in enumerate(x) if t == 0), len(x))
        ny = next((i + 1 for i, t in enumerate(y) if t == 3), len(y))
        weights = weights[:ny, :nx]
        fig, ax = plt.subplots(figsize=(max(8, nx * .35), max(4, ny * .3)))
        im = ax.imshow(weights, aspect="auto", cmap="Blues", vmin=0)
        ax.set_xticks(range(nx), [source.words[i] for i in x[:nx]], rotation=60, ha="right")
        ax.set_yticks(range(ny), [target.words[i] for i in y[:ny]])
        ax.set(xlabel="German source", ylabel="English generation")
        fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(path / "attention.png", dpi=180)
        plt.close(fig)
        write_json(path / "attention.json", {"source_ids": x[:nx], "target_ids": y[:ny],
                   "weights": weights.tolist()})


def save_predictions(path, predictions, references, sources):
    with path.open("w", encoding="utf-8") as f:
        for p, r, s in zip(predictions, references, sources):
            f.write(json.dumps({"source": s, "reference": r, "prediction": p}, ensure_ascii=False) + "\n")


def train_one(config, folder, data, meta, args):
    folder.mkdir(parents=True, exist_ok=True)
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Configuration differs in {folder}; choose a new --output directory")
    if (folder / "validation.json").exists():
        return json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    source, target, sets = data
    seed = config["seed"]
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    batches = loaders(sets, args.batch_size, seed, args.smoke)
    model = make_model(config["model"], len(source), len(target), config["hidden"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2)
    write_json(config_file, config)
    write_json(folder / "vocab.json", {"source": source.words, "target": target.words})
    history, best, best_epoch, bad, train_seconds = [], math.inf, 0, 0, 0.
    sync(device); started = time.perf_counter()
    for e in range(1, args.epochs + 1):
        sync(device); t0 = time.perf_counter()
        loss, train_nll = epoch(model, batches["train"], device, optimizer, smoothing=.1)
        sync(device); seconds = time.perf_counter() - t0
        train_seconds += seconds
        valid, _ = epoch(model, batches["validation"], device)
        row = {"epoch": e, "train_loss": train_nll, "smoothed_train_loss": loss, "valid_loss": valid,
               "valid_perplexity": math.exp(min(valid, 50)), "train_seconds": seconds,
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"{folder.name} epoch {e}: train={loss:.4f}, valid={valid:.4f}, {seconds:.1f}s", flush=True)
        write_json(folder / "history.json", history)
        if valid < best:
            best, best_epoch, bad = valid, e, 0
            torch.save(model.state_dict(), folder / "best.pt")
        else:
            bad += 1
        scheduler.step(valid)
        if bad >= args.patience:
            break
    sync(device); fit_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    pred, refs, texts, attention = predict(model, batches["validation"], target, device, args.max_len)
    plots(history, folder, attention, source, target)
    save_predictions(folder / "validation_predictions.jsonl", pred, refs, texts)
    scores = metrics(pred, refs)
    result = {"config": config, "parameters": sum(p.numel() for p in model.parameters()),
              "training_seconds": train_seconds, "fit_seconds": fit_seconds,
              "best_epoch": best_epoch, "best_valid_loss": best, "validation": scores,
              "processed_sizes": {s: len(b.dataset) for s, b in batches.items()}, "data": meta}
    write_json(folder / "validation.json", result)
    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize(items, key):
    values = [r[key] for r in items]
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None, "n": len(values)}


def evaluate_checkpoint(folder, data, args):
    """Final test evaluation; never called inside parameter or variant selection."""
    marker = folder / "test.json"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    source, target, sets = data
    saved_vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    if saved_vocab != {"source": source.words, "target": target.words}:
        raise ValueError("Checkpoint vocabulary differs from current training data")
    original = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    sizes = {s: len(b.dataset) for s, b in loaders(sets, args.batch_size, cfg["seed"], args.smoke).items()}
    if original["processed_sizes"] != sizes:
        raise ValueError("Smoke/full-data mismatch; use matching --smoke settings")
    manifest = json.loads((folder.parent / "manifest.json").read_text(encoding="utf-8"))
    if manifest["max_len"] != args.max_len or manifest["smoke"] != args.smoke:
        raise ValueError("Use the original decoding length and smoke setting")
    if marker.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if "BERTScore-F1" in old or args.no_bert:
            return old
    device = torch.device(args.device)
    model = make_model(cfg["model"], len(source), len(target), cfg["hidden"], cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    batch = loaders(sets, args.batch_size, cfg["seed"], args.smoke)["test"]
    pred, refs, texts, _ = predict(model, batch, target, device, args.max_len)
    save_predictions(folder / "test_predictions.jsonl", pred, refs, texts)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    result = metrics(pred, refs)
    # An unavailable required metric is a visible error, never an apparent successful evaluation.
    if not args.no_bert:
        result["BERTScore-F1"] = bertscore(pred, refs, device)
    result["samples"] = len(refs)
    result["complete_required_metrics"] = not args.no_bert
    write_json(marker, result)
    return result


def experiment(args, data, meta):
    source, target, _ = data
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"data": meta, "smoke": args.smoke, "max_len": args.max_len,
                "plan": {"suite": args.suite, "model": None if args.suite else args.model,
                         "seeds": args.seeds, "trials": args.trials, "epochs": args.epochs,
                         "batch_size": args.batch_size, "patience": args.patience},
                "code_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in
                    sorted(Path(__file__).parent.glob("*.py")))).hexdigest()}
    if (output / "manifest.json").exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Different data/code/smoke settings: choose a new --output")
    write_json(output / "manifest.json", manifest)
    write_json(output / "environment.json", {"python": sys.version, "torch": torch.__version__,
               "platform": platform.platform(), "device": args.device,
               "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None})
    budget = sum(p.numel() for p in make_model("rnn", len(source), len(target), 256, .2).parameters())
    chosen, summary = {}, {}
    names = CORE + PROBES if args.suite else [args.model]
    for name in names:
        hidden = matched_hidden(name, len(source), len(target), budget)
        count = sum(p.numel() for p in make_model(name, len(source), len(target), hidden, .2).parameters())
        if name != "rnn_narrow" and abs(count / budget - 1) > .1:
            raise ValueError(f"{name} exceeds 10% parameter budget tolerance")
        trials = []
        # Select one learning rate per family on validation. Keep all GRU contrasts paired.
        if args.suite and name not in ("rnn", "transformer"):
            rates = [summary["rnn"]["selected_config"]["lr"]]
        else:
            rates = ([.0005, .001] if name == "transformer" else [.001, .0005])[:args.trials]
        for i, lr in enumerate(rates):
            cfg = {"model": name, "hidden": hidden, "dropout": .2, "lr": lr,
                   "seed": args.seeds[0], "epochs": args.epochs, "batch_size": args.batch_size,
                   "patience": args.patience, "label_smoothing": .1, "device": args.device}
            folder = output / f"{name}_trial{i}_seed{args.seeds[0]}"
            trials.append((folder, train_one(cfg, folder, data, meta, args)))
        winner, best = max(trials, key=lambda r: r[1]["validation"]["BLEU-4"])
        selected = [(winner, best)]
        repeat = not args.suite or name in CORE or name == "rnn_narrow"
        for seed in (args.seeds[1:] if repeat else []):
            cfg = dict(best["config"], seed=seed)
            folder = output / f"{name}_selected_seed{seed}"
            selected.append((folder, train_one(cfg, folder, data, meta, args)))
        chosen[name] = [str(p) for p, _ in selected]
        summary[name] = {"parameters": count, "budget_ratio": count / budget,
                         "selected_config": best["config"],
                         "search_training_seconds": sum(r["training_seconds"] for _, r in trials),
                         "validation_BLEU-4": summarize([r["validation"] for _, r in selected], "BLEU-4"),
                         "training_seconds": summarize([r for _, r in selected], "training_seconds")}
        write_json(output / "summary.json", summary)
        write_json(output / "selected_runs.json", chosen)
    # Test access starts only after every choice above has been frozen on validation data.
    for name, folders in chosen.items():
        tests = [evaluate_checkpoint(Path(p), data, args) for p in folders]
        summary[name]["test"] = {key: summarize(tests, key) for key in
            ("BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore-F1") if key in tests[0]}
        write_json(output / "summary.json", summary)
    metric_names = ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore-F1"]
    fields = ["model", "parameters", "valid_BLEU4_mean", "valid_BLEU4_std", "train_seconds_mean"]
    fields += [f"test_{m}_{s}" for m in metric_names for s in ("mean", "std")]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(fields)
        for name, row in summary.items():
            w.writerow([name, row["parameters"], row["validation_BLEU-4"]["mean"],
                        row["validation_BLEU-4"]["std"], row["training_seconds"]["mean"]]
                       + [row["test"].get(m, {}).get(s, "") for m in metric_names for s in ("mean", "std")])
    if args.suite:
        from study import analyze
        analyze(output, data, args)
    print(f"Summary saved to {output}", flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", "--all", action="store_true", help="3 core models, a width control and 2 exploratory variants")
    p.add_argument("--model", choices=MODELS, default="rnn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--trials", type=int, choices=[1, 2], default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max-len", type=int, default=60)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data", type=Path, default=root / "data" / "multi30k")
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true", help="64 train / 16 valid / 16 test; not report evidence")
    p.add_argument("--no-bert", action="store_true", help="incomplete metric pass; final evaluation defaults to BERTScore")
    p.add_argument("--evaluate", type=Path, help="only evaluate an existing run directory")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.max_len, args.patience) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("positive epochs/batch size and distinct seeds are required")
    if args.smoke:
        args.epochs, args.trials, args.seeds, args.max_len, args.no_bert = 1, 1, [42], 15, True
    args.output = (args.output or root / ("results_smoke" if args.smoke else "results")).resolve()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    source, target, sets, meta = load_data(args.data.resolve())
    data = source, target, sets
    print(f"{meta['direction']}: {meta['split_sizes']}; vocab={meta['vocab_sizes']}", flush=True)
    if args.evaluate:
        print(evaluate_checkpoint(args.evaluate.resolve(), data, args))
    else:
        experiment(args, data, meta)


if __name__ == "__main__":
    main()
