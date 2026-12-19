"""Audit the archived experiment. Optionally rescore translations against local data."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(ROOT/"code/extension"))
from layout import METRICS, Results

CORE = ("rnn", "rnn_attention", "transformer", "rnn_narrow")
SEEDS = [42, 43, 44]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_values(row, expected):
    for k, value in expected.items():
        if isinstance(value, float):
            assert math.isfinite(value) and math.isclose(float(row[k]), value, abs_tol=1e-9), (k, row[k], value)
        else:
            assert str(row[k]) == str(value), (k, row[k], value)


def predictions(path, size, split, hashes, raw, scores):
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == size and [r["index"] for r in records] == list(range(size)), path
    keys = [r["pair_sha256"] for r in records]
    assert keys == hashes.setdefault(split, keys), path
    assert all(isinstance(r["prediction"], str) and len(r["pair_sha256"]) == 64 for r in records)
    if raw:
        from data import metrics
        actual = metrics([r["prediction"] for r in records], raw[split]["en"])
        check_values(scores, actual)


def check_studies(root, hashes, tested):
    sizes = {"all": 1000, "1-10": 528, "11-15": 364, "16+": 108}
    length = rows(root, "study/length.csv")
    gains = rows(root, "study/attention_gain.csv")
    assert len(length) == 48 and len(gains) == 24
    by_length = {(r["model"], int(r["seed"]), r["group"]): r for r in length}
    paired = {(r["control"], int(r["seed"]), r["group"]): r for r in gains}
    for seed in SEEDS:
        for group, size in sizes.items():
            for model in CORE:
                entry = by_length[model, seed, group]
                assert int(entry["n"]) == size
                if group == "all":
                    check_values(entry, {m: tested[model, seed][m] for m in METRICS[:-1]})
            att = by_length["rnn_attention", seed, group]
            for control in ("rnn", "rnn_narrow"):
                base = by_length[control, seed, group]
                if control == "rnn_narrow":
                    assert att["hidden_or_ff"] == base["hidden_or_ff"]
                check_values(paired[control, seed, group], {
                    "n": size, "delta_bleu4": float(att["BLEU-4"]) - float(base["BLEU-4"]),
                    "delta_rouge": float(att["ROUGE-L"]) - float(base["ROUGE-L"])})
    cases = read(root / "study/occlusion_cases.json")
    summary = read(root / "study/occlusion_summary.json")
    assert not summary["smoke"] and summary["split"] == "validation" and summary["sampling_seed"] == 2026
    pairs = None
    for model in ("rnn_attention", "transformer"):
        records = cases[model]
        ids = [(r["index"], r["target_pos"], r["target"]) for r in records]
        assert len(records) == len({i for i, _, _ in ids}) == 128
        assert pairs is None or pairs == ids
        pairs = ids
        for r in records:
            assert r["pair_sha256"] == hashes["validation"][r["index"]]
            top = r["weights"].index(max(r["weights"]))
            drops = r["logp_drop"]
            assert top == r["top"] and r["top_drop"] == drops[top]
            other = mean(drops[:top] + drops[top + 1:])
            assert math.isclose(r["gap"], drops[top] - other, abs_tol=2e-6, rel_tol=1e-6)
        check_values(summary[model], dict(seed=42, n=128,
            mean_top_drop=mean(r["top_drop"] for r in records),
            mean_other_drop=mean(r["other_mean"] for r in records),
            mean_gap=mean(r["gap"] for r in records),
            positive_fraction=mean(r["gap"] > 0 for r in records)))
    for name in ("length.png", "occlusion.png"):
        assert (root / "study" / name).stat().st_size > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Multi30k directory for BLEU and ROUGE-L recomputation")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    paths = Results(args.work)
    root = paths.base
    if not __debug__:
        parser.error("Run without -O to enable assertions")
    manifest, plan = read(root / "manifest.json"), read(EXP / "plan.json")
    assert not manifest["smoke"] and plan["seeds"] == SEEDS and plan["max_len"] == manifest["max_len"] == 60
    check_values(plan, manifest["plan"])
    sizes = manifest["data"]["split_sizes"]
    assert sizes == dict(train=29000, validation=1014, test=1000)
    code = b"".join(p.read_bytes() for p in sorted((ROOT / "code").glob("*.py")))
    assert hashlib.sha256(code).hexdigest() == manifest["code_sha256"], "Training source changed"
    raw, hashes = {}, {}
    if args.data:
        sys.path.insert(0, str(ROOT / "code"))
        from datasets import load_from_disk
        data = load_from_disk(str(args.data.resolve()))
        for split in ("validation", "test"):
            raw[split] = data[split].to_dict()
            hashes[split] = [hashlib.sha256((s + "\0" + t).encode()).hexdigest()
                             for s, t in zip(raw[split]["de"], raw[split]["en"])]

    selected = paths.selected()
    summary = read(root / "summary.json")
    assert set(selected) == set(summary) == {*CORE, "bigru", "luong"}
    chosen = {folder for group in selected.values() for folder in group}
    assert len(chosen) == 14
    specs = {s["run"]:s for s in plan["runs"]}
    assert len(specs)==16 and set(specs)=={p.parent.name for p in paths.runs.glob("*/history.json")}
    if not args.work:
        runs, tests, epochs = [rows(root, f) for f in ("runs.csv", "test_runs.csv", "epochs.csv")]
        assert (len(runs),len(tests),len(epochs)) == (16,14,320)
        assert {r["run"] for r in runs} == set(specs)
        assert {paths.runs/t["run"] for t in tests} == chosen
    validation, tested = {}, {}
    epoch_count = 0
    for name, spec in specs.items():
        folder = paths.runs / name
        cfg = read(folder / "config.json" if args.work else EXP / spec["config"])
        v = validation[name] = read(folder / "validation.json")
        assert spec["run"] == name and cfg == v["config"] and v["data"] == manifest["data"]
        assert v["processed_sizes"] == sizes and (folder / "loss.png").stat().st_size
        h = read(folder / "history.json")
        epoch_count += len(h)
        assert 0 < len(h) <= cfg["epochs"] == 20
        assert [e["epoch"] for e in h] == list(range(1,len(h)+1))
        if not args.work:
            subset = [e for e in epochs if e["run"] == name]
            for entry, saved in zip(h, subset, strict=True):
                check_values(saved, entry)
        best = min(h, key=lambda x: x["valid_loss"])
        assert (best["epoch"], best["valid_loss"]) == (v["best_epoch"], v["best_valid_loss"])
        use = folder in chosen
        assert use == (folder / "test.json").exists()
        if args.work:
            assert name.startswith(cfg["model"]+"_") and name.endswith(f'seed{cfg["seed"]}')
            assert math.isclose(v["training_seconds"],sum(e["train_seconds"] for e in h))
            assert len(h)==cfg["epochs"] or len(h)-v["best_epoch"]>=cfg["patience"]
        else:
            assert use == spec["tested"]
            row = next(r for r in runs if r["run"]==name)
            check_values(row, dict(model=cfg["model"], seed=cfg["seed"], lr=cfg["lr"], width=cfg["hidden"],
                         parameters=v["parameters"], epochs=len(h), best_epoch=best["epoch"], selected=use,
                         valid_NLL=best["valid_loss"], valid_BLEU4=v["validation"]["BLEU-4"],
                         train_seconds=v["training_seconds"], fit_seconds=v["fit_seconds"]))
        predictions(folder / "validation_predictions.jsonl", 1014, "validation", hashes, raw, v["validation"])
        if use:
            t = read(folder / "test.json")
            assert t["complete_required_metrics"] and t["samples"] == 1000
            if not args.work:
                check_values(next(r for r in tests if r["run"] == name), dict(model=cfg["model"], seed=cfg["seed"], **t))
            tested[cfg["model"], cfg["seed"]] = t
            predictions(folder / "test_predictions.jsonl", 1000, "test", hashes, raw, t)

    comparisons = rows(root, "comparison.csv")
    assert len(comparisons) == 6
    for model, folders in selected.items():
        seeds = SEEDS if model in CORE else [42]
        vals = [validation[path.name] for path in folders]
        trials = [v for v in validation.values() if v["config"]["model"] == model and v["config"]["seed"] == 42]
        assert vals[0] == max(trials, key=lambda v: v["validation"]["BLEU-4"])
        s = summary[model]
        assert [v["config"] for v in vals] == [dict(s["selected_config"], seed=i) for i in seeds]
        row = next(r for r in comparisons if r["model"] == model)
        check_values(row, dict(parameters=s["parameters"], valid_BLEU4_mean=mean(v["validation"]["BLEU-4"] for v in vals),
                               train_seconds_mean=mean(v["training_seconds"] for v in vals)))
        for m in METRICS:
            scores = [tested[model, i][m] for i in seeds]
            avg, sd = mean(scores), stdev(scores) if len(scores) > 1 else None
            check_values(s["test"][m], dict(mean=avg, std=sd, n=len(scores)))
            check_values(row, {f"test_{m}_mean": avg, f"test_{m}_std": sd if sd is not None else ""})
    check_studies(root, hashes, tested)
    print(f"OK: training source, 16 runs, {epoch_count} epochs, 14 tests, 5 metrics, 3 studies.")
    if args.data:
        print("Recomputed BLEU-1/2/4 and ROUGE-L for all validation and test predictions.")


if __name__ == "__main__":
    main()
