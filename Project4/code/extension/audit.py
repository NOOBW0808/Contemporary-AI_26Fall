"""Recompute archived scores, check validation-only selection and export comparisons."""
import argparse
import csv
import math
import json
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from sacrebleu.metrics import BLEU

from evaluate import BATCH, LIMIT, WIDTH, SEEDS, POLICIES, choose, lexical, source_hash
from fit import ROOT, dataset, digest, pairs_hash, read, save
from data import metrics

from layout import METRICS, Results, result_arguments


def baseline_predictions(folder, hashes):
    path = folder / "test_predictions.jsonl"
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    assert [(x["index"], x["pair_sha256"]) for x in records] == list(enumerate(hashes)), path
    return [x["prediction"] for x in records]


def aligned(path, hashes):
    records = read(path)
    assert len(records) == len(hashes)
    for i, (row, key) in enumerate(zip(records, hashes)):
        assert row["index"] == i and row["pair_sha256"] == key, path
    return [r["prediction"] for r in records]


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(groups, refs, comparisons=None):
    """Shared sentence resampling across systems and seeds. Use corpus counts, not sentence BLEU."""
    metric = BLEU(tokenize="13a")
    refs = [r.lower() for r in refs]
    rng = np.random.default_rng(20261219)
    indexes = rng.integers(len(refs), size=(2000, len(refs)))
    def samples(hyp):
        hyp = [h.lower() for h in hyp]
        stats = np.asarray(metric._extract_corpus_statistics(hyp, [refs]))
        def corpus(t):
            return BLEU.compute_bleu(t[2:6], t[6:10], t[0], t[1]).score
        ref = metric.corpus_score(hyp, [refs]).score
        assert math.isclose(corpus(stats.sum(0)), ref, abs_tol=1e-9)
        draws = [corpus(row) for block in np.array_split(indexes, 40) for row in stats[block].sum(1)]
        return np.array([ref, *draws])
    vals = {k: np.mean([samples(h) for h in members], axis=0) for k, members in groups.items()}
    result = {}
    if comparisons is None:
        comparisons = [("joint", "transformer"), ("joint", "original_greedy"),
                 ("ensemble", "joint"), ("transformer", "original_greedy"),
                 ("rnn_attention", "original_gru")]
    for a, b in comparisons:
        diff = vals[a] - vals[b]
        lo, hi = np.quantile(diff[1:], [.025, .975])
        result[a+" minus "+b] = dict(delta=float(diff[0]), low=float(lo), high=float(hi))
    return dict(seed=20261219, draws=2000, unit="paired sentence, fixed trained systems", comparisons=result)


def check_values(saved, actual):
    """Allow last-bit differences in floating point results across platforms."""
    if isinstance(actual, dict):
        assert saved.keys() == actual.keys()
        for key in actual:
            check_values(saved[key], actual[key])
    elif isinstance(actual, float):
        assert math.isclose(saved, actual, rel_tol=1e-10, abs_tol=1e-9), (saved, actual)
    else:
        assert saved == actual, (saved, actual)


def check(out, raw, paths=Results()):
    choice = read(out/"selection.json")
    result = read(out/"test.json")
    assert choice["source"] == source_hash()
    assert (choice["beam"], choice["limit"], choice["batch_size"]) == (WIDTH, LIMIT, BATCH)
    assert result["selection"] == digest((out/"selection.json").read_bytes())
    assert result["samples"] == 1000 and "microsoft/deberta-large-mnli" in result["bert_signature"]
    assert choice["training"] == pairs_hash(raw["train"])
    hashes = {}
    for k in ("validation", "test"):
        split = raw[k]
        assert (choice if k=="validation" else result)[k] == pairs_hash(split)
        hashes[k] = [digest((s+"\0"+r).encode()) for s, r in zip(split["de"], split["en"])]
    val = raw["validation"]["en"]
    refs = raw["test"]["en"]
    candidates, rows = {}, []
    expected = {(f, m, (s,)) for s in SEEDS for f, m in [
        ("joint", "best"), ("joint", "avg5"), ("transformer", "original"), ("rnn_attention", "original")]}
    expected.add(("joint", choice["systems"]["joint_42"]["mode"], SEEDS))
    for path in sorted((out/"validation").glob("*/scores.json")):
        record = read(path)
        spec = record["spec"]
        expected.remove((spec["family"], spec["mode"], tuple(spec["seeds"])))
        assert spec["validation"] == choice["validation"] and spec["source"] == choice["source"]
        key = "ensemble" if len(spec["seeds"])>1 else spec["family"]
        for seed, weights in zip(spec["seeds"], spec["weights"], strict=True):
            run = read(out/"training"/f'{spec["family"]}_{seed}.json')
            assert run["config"]["seed"] == seed
            if spec["family"] == "joint":
                assert run["config"]["tokenizer"]["train"] == choice["training"]
                assert run["config"]["validation"] == choice["validation"]
                log = run["history"]
                assert [r["epoch"] for r in log] == list(range(1, 41))
                assert len({r["train"]["tokens"] for r in log}) == 1
                best = sorted(log, key=lambda r: r["valid"]["nll"])[:1 if spec["mode"]=="best" else 5]
                assert list(weights) == [f'epoch{r["epoch"]}.pt' for r in best]
                assert run["config"]["source"] == digest(Path(__file__).with_name("fit.py").read_bytes()
                                                        + (ROOT/"code/models.py").read_bytes())
        candidates.setdefault(key, []).append(record)
        assert set(record["scores"]) == {"greedy", *POLICIES}
        for policy, scores in record["scores"].items():
            texts = aligned(path.parent/f"{policy}.json", hashes["validation"])
            actual = lexical(texts, val)
            assert all(math.isclose(v, scores[k], abs_tol=1e-8) for k,v in actual.items()), path
            rows.append(dict(group=key, seeds="-".join(map(str,spec["seeds"])), mode=spec["mode"],
                             policy=policy, **scores))
    assert not expected and len(rows) == 65
    assert len(choice["systems"]) == 10 and result["systems"].keys() == choice["systems"].keys()
    predictions, table = {}, []
    for name, spec in choice["systems"].items():
        group = name if name=="ensemble" else spec["family"]
        win = choose(candidates[group])
        check_values({k: spec[k] for k in win}, win)
        assert (spec["seeds"] == list(SEEDS) and spec["family"] == "joint") if name == "ensemble" else (
            len(spec["seeds"]) == 1 and spec["seeds"][0] in SEEDS and name == f'{group}_{spec["seeds"][0]}')
        hyp = aligned(out/"test"/f"{name}.json", hashes["test"])
        predictions.setdefault(group, []).append(hyp)
        info = result["systems"][name]
        assert info["parameters"] == (6315520*len(spec["seeds"]) if spec["family"]=="joint"
                                      else {"transformer":3200444, "rnn_attention":3202924}[group])
        scores = lexical(hyp, refs)
        f1 = read(out/"bert"/f"{name}.json")
        assert len(f1)==len(refs) and all(math.isfinite(v) for v in f1)
        assert abs(mean(f1)-info["scores"]["BERTScore-F1"]) < 1e-6
        assert all(math.isclose(v, info["scores"][k], abs_tol=1e-8) for k,v in scores.items()), name
        assert all(math.isclose(v, info["original_protocol"][k], abs_tol=1e-8)
                   for k,v in metrics(hyp, refs).items())
        table.append(dict(system=name, parameters=info["parameters"], mode=spec["mode"],
                          policy=spec["policy"], seconds=info["seconds"], **info["scores"]))
    for name in ["luong", "rnn_attention"]:
        diag = read(out/f"diagnostic_{name}.json")
        assert sum(r["tokens"] for r in diag["rows"]) == diag["tokens"]
        for k, v in diag["per_token"].items():
            assert math.isclose(sum(r[k] for r in diag["rows"])/diag["tokens"], v)
    speed = read(out/"speed.json")
    assert len(speed["trials"]) == 6 and all(t["seconds"]>0 for t in speed["trials"])
    assert len({t["translations"] for t in speed["trials"]}) == 1
    assert all(t["different"] == 0 for t in speed["trials"])
    for flag, key in [(True, "cached_median"), (False, "full_median")]:
        times = [t["seconds"] for t in speed["trials"] if t["cached"] == flag]
        assert len(times) == 3 and math.isclose(median(times), speed[key])
    assert math.isclose(speed["full_median"] / speed["cached_median"], speed["speedup"])
    for key, name in [("original_greedy", "transformer"), ("original_gru", "rnn_attention")]:
        predictions[key] = []
        for folder in paths.selected()[name]:
            predictions[key].append(baseline_predictions(folder, hashes["test"]))
    summary = {}
    for family in ("rnn_attention", "transformer", "joint", "ensemble"):
        group = [r for r in table if r["system"]==family or r["system"].startswith(family+"_")]
        assert len(group)==(1 if family=="ensemble" else 3)
        summary[family] = {k: dict(mean=mean(r[k] for r in group),
                                  sd=stdev(r[k] for r in group) if len(group)>1 else None) for k in METRICS}
    return rows, table, summary, predictions, refs


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"data/multi30k")
    p.add_argument("--export", action="store_true", help="write CSV files, summary and confidence intervals")
    a, paths = result_arguments(p, "extension")
    rows, table, summary, predictions, refs = check(a.out, dataset(a.data), paths)
    print("Verified 120 epochs, 65 validation outputs, 10 test outputs and saved F1 means.", flush=True)
    if a.export:
        write_table(a.out/"validation.csv", rows)
        write_table(a.out/"test.csv", table)
        save(a.out/"summary.json", summary)
        save(a.out/"paired.json", paired(predictions, refs))
    else:
        check_values(read(a.out/"summary.json"), summary)
        check_values(read(a.out/"paired.json"), paired(predictions, refs))
    print(summary)


if __name__ == "__main__":
    main()
