"""Paired translation contrasts and a held-out source-word occlusion diagnostic."""
import csv
import json
import random
import statistics
from pathlib import Path

import torch

from data import metrics, tokens, write_json
from models import make_model

LABELS = {"rnn": "GRU", "rnn_narrow": "GRU (same width)",
          "rnn_attention": "GRU + attention", "transformer": "Transformer"}
BINS = ("1-10", "11-15", "16+")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def length_scores(chosen):
    """All contrasts use the same source, reference, order and seed."""
    records, pairs = [], []
    reference = None
    for name in LABELS:
        for path in chosen[name]:
            folder = Path(path)
            cfg = read(folder / "config.json")
            rows = [json.loads(s) for s in (folder / "test_predictions.jsonl").read_text(
                encoding="utf-8").splitlines()]
            keys = [(r["source"], r["reference"]) for r in rows]
            if reference is None:
                reference = keys
            if keys != reference:
                raise ValueError("Unpaired test rows")
            groups = {b: [] for b in BINS}
            for row in rows:
                n = len(row["source"].split())
                groups[BINS[int(n > 10) + int(n > 15)]].append(row)
            for group, subset in {"all": rows, **groups}.items():
                if not subset:
                    continue
                scores = metrics([r["prediction"] for r in subset], [r["reference"] for r in subset])
                records.append(dict(model=name, seed=cfg["seed"], group=group, n=len(subset),
                                    hidden_or_ff=cfg["hidden"], **scores))
    lookup = {(r["model"], r["seed"], r["group"]): r for r in records}
    for r in records:
        if r["model"] != "rnn_attention":
            continue
        for base in ("rnn", "rnn_narrow"):
            control = lookup[base, r["seed"], r["group"]]
            if base == "rnn_narrow" and r["hidden_or_ff"] != control["hidden_or_ff"]:
                raise ValueError("Control widths differ")
            pairs.append(dict(seed=r["seed"], group=r["group"], n=r["n"], control=base,
                              delta_bleu4=r["BLEU-4"] - control["BLEU-4"],
                              delta_rouge=r["ROUGE-L"] - control["ROUGE-L"]))
    return records, pairs


def eligible(ids, vocab):
    return [j for j, token in enumerate(ids.tolist())
            if token >= 4 and any(c.isalpha() for c in vocab.words[token])]


def examples(data, smoke):
    # One target per sentence, fixed before inspecting any attention or prediction.
    source, target, sets = data
    rng = random.Random(2026)
    indices = list(range(16 if smoke else len(sets["validation"])))
    rng.shuffle(indices)
    cases = []
    for i in indices:
        x, y, ref, src = sets["validation"][i]
        positions, targets = eligible(x, source), eligible(y, target)
        if len(positions) < 2 or not targets:
            continue
        cases.append((i, x, y, src, ref, positions, rng.choice(targets)))
        if len(cases) == (4 if smoke else 128):
            break
    return cases


@torch.inference_mode()
def occlude(model, case, source, target, device):
    """Compare every single-word UNK replacement with the unmodified source."""
    i, x, y, src, ref, positions, t = case
    batch = x.repeat(len(positions) + 1, 1)
    batch[torch.arange(1, len(batch)), positions] = 1
    prefix = y[:t].expand(len(batch), -1)
    logits, attention = model(batch.to(device), prefix.to(device), return_attention=True)
    logp = logits[:, -1].log_softmax(-1)[:, int(y[t])].cpu()
    weights = attention[0, -1, positions].cpu()
    drops = logp[0] - logp[1:]
    top = int(weights.argmax())
    other = (drops.sum() - drops[top]) / (len(drops) - 1)
    return dict(index=i, source=src, reference=ref, target_pos=t, target=target.words[int(y[t])],
                positions=positions, words=[source.words[int(x[j])] for j in positions],
                weights=weights.tolist(), logp_drop=drops.tolist(), top=top,
                top_drop=float(drops[top]), other_mean=float(other),
                gap=float(drops[top] - other), strongest=int(drops.argmax()))


def figures(folder, scores, details, smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = [g for g in BINS if any(r["group"] == g for r in scores)]
    for name, label in LABELS.items():
        series = [[r["BLEU-4"] for r in scores if r["group"] == g and r["model"] == name]
                  for g in groups]
        ax.plot(range(len(groups)), [statistics.mean(v) for v in series], marker="o", label=label)
        for i, values in enumerate(series):
            ax.scatter([i] * len(values), values, s=8, color=ax.lines[-1].get_color(), alpha=.5)
    counts = [next(r["n"] for r in scores if r["group"] == g) for g in groups]
    ax.set_xticks(range(len(groups)), [f"{g} (n={n})" for g, n in zip(groups, counts)])
    ax.set(xlabel="German source length (words)", ylabel="Corpus BLEU-4",
           title="Smoke check only" if smoke else "Length effects across matched seeds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "length.png", dpi=180)
    plt.close(fig)

    # Use the first preselected sentence for both networks, even if the result is negative.
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, squeeze=False)
    for j, (name, rows) in enumerate(details.items()):
        row = rows[0]
        positions = range(len(row["words"]))
        colors = ["#d97706" if k == row["top"] else "#247082" for k in positions]
        axes[0, j].bar(positions, row["weights"], color=colors)
        axes[0, j].set_title(LABELS[name])
        axes[1, j].bar(positions, row["logp_drop"], color=colors)
        axes[1, j].axhline(0, color="black", lw=.6)
        axes[1, j].set_xticks(list(positions), row["words"], rotation=50, ha="right")
    axes[0, 0].set_ylabel("Attention weight")
    axes[1, 0].set_ylabel("Drop in log P(reference word)")
    fig.suptitle(("Smoke check only | " if smoke else "") +
                 f"Validation #{row['index']} | reference word: {row['target']} | orange: peak attention")
    fig.tight_layout()
    fig.savefig(folder / "occlusion.png", dpi=180)
    plt.close(fig)


def analyze(output, data, args):
    chosen = read(output / "selected_runs.json")
    folder = output / "study"
    folder.mkdir(exist_ok=True)
    scores, pairs = length_scores(chosen)
    save_csv(folder / "length.csv", scores)
    save_csv(folder / "attention_gain.csv", pairs)
    source, target, _ = data
    cases = examples(data, args.smoke)
    details, summary = {}, {"smoke": args.smoke, "split": "validation", "sampling_seed": 2026}
    for name in ("rnn_attention", "transformer"):
        path = Path(chosen[name][0])
        cfg = read(path / "config.json")
        model = make_model(name, len(source), len(target), cfg["hidden"], cfg["dropout"])
        model.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
        model.to(args.device).eval()
        rows = [occlude(model, case, source, target, args.device) for case in cases]
        details[name] = rows
        summary[name] = dict(seed=cfg["seed"], n=len(rows),
                             mean_top_drop=statistics.mean(r["top_drop"] for r in rows),
                             mean_other_drop=statistics.mean(r["other_mean"] for r in rows),
                             mean_gap=statistics.mean(r["gap"] for r in rows),
                             positive_fraction=statistics.mean(r["gap"] > 0 for r in rows))
        del model
    write_json(folder / "occlusion_cases.json", details)
    write_json(folder / "occlusion_summary.json", summary)
    figures(folder, scores, details, args.smoke)
