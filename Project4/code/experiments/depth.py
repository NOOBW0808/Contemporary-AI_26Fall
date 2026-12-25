"""Rebuild or verify diagnostics from archived outputs. No training or model inference."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/extension"))
from layout import ROOT, Results

SEEDS = (42, 43, 44)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, item):
    if not condition:
        raise ValueError(f"Inconsistent archive: {item}")


def histories(paths=Results()):
    chosen = {p for group in paths.selected().values() for p in group}
    selection = read(paths.extension/"selection.json")["systems"]
    for path in sorted(paths.runs.glob("*/history.json")):
        info = read(path.with_name("validation.json"))
        cfg = info["config"]
        yield "base", path, cfg["model"], cfg["seed"], cfg["batch_size"], read(path), (
            "best" if path.parent in chosen else "validation only")
    for path in sorted((paths.extension / "training").glob("joint_*.json")):
        obj = read(path)
        yield "extension", path, "joint", obj["config"]["seed"], obj["config"]["batch"], obj["history"], selection[path.stem]["mode"]
    for path in sorted(paths.controls.glob("*/lock.json")):
        obj = read(path)
        cfg = obj["config"]
        yield "controls", path, cfg["name"], cfg["seed"], cfg["batch"], obj["history"], "best"


def convergence(paths=Results()):
    runs, curves = [], []
    for stage, path, name, seed, batch, history, use in histories(paths):
        epochs = len(history)
        require([r["epoch"] for r in history] == list(range(1, epochs + 1)), path)
        if stage == "base":
            train = [r["train_loss"] for r in history]
            valid = [r["valid_loss"] for r in history]
            grad = [None] * epochs
        else:
            train = [r["train"]["nll"] for r in history]
            valid = [r["valid"]["nll"] for r in history]
            grad = [r["train"]["grad_norm"] for r in history]
        best = sorted(range(epochs), key=valid.__getitem__)
        b = best[0]
        if stage == "controls":
            require(read(path)["selected"]["epoch"] == b + 1, path)
        if stage == "base":
            require(read(path.with_name("validation.json"))["best_epoch"] == b + 1, path)
        key = dict(stage=stage, name=name, seed=seed, log=path.relative_to(paths.root).as_posix())
        for i, entry in enumerate(history):
            curves.append(dict(**key, epoch=i+1, train=train[i], valid=valid[i], grad=grad[i], lr=entry["lr"]))
        runs.append(dict(**key, usage=use, batch=batch, epochs=epochs,
                         best_epoch=b+1, best_valid=valid[b], train_at_best=train[b],
                         avg_epochs=" ".join(str(i+1) for i in best[:5]) if use=="avg5" else "",
                         final_train=train[-1], final_valid=valid[-1], final_gap=valid[-1]-train[-1],
                         train_last5=train[-1]-train[max(0, epochs-6)], valid_last5=valid[-1]-valid[max(0, epochs-6)],
                         rebound=valid[-1]-valid[b], last_grad=grad[-1]))
    require(len(runs)==38 and (paths.work or len(curves)==820), "training coverage")
    return runs, curves


def luong(paths=Results()):
    scores = {(r["name"], int(r["seed"])): r for r in table(paths.controls / "controls.csv")}
    rows = []
    for seed in SEEDS:
        row = dict(seed=seed)
        diagnostics = []
        for kind in ("raw", "scaled"):
            name = "luong_" + kind
            stats = read(paths.controls / f"{name}_{seed}/attention.json")
            score = scores[name, seed]
            diagnostics.append(stats["rows"])
            row[kind+"_bleu"] = float(score["BLEU-4"])
            for i, metric in enumerate(("boundary", "entropy", "nll", "zero_delta"), 1):
                value = sum(r[i] for r in stats["rows"]) / stats["positions"]
                require(math.isclose(value, float(score[metric]), abs_tol=1e-8), (name, seed, metric))
                row[kind+"_"+metric] = value
        pairs = list(zip(*diagnostics, strict=True))
        require(len(pairs)==1014 and all(a[0]==b[0] for a,b in pairs), seed)
        valid = [(a,b) for a,b in pairs if a[0]]
        row.update(delta=row["scaled_bleu"]-row["raw_bleu"], sentences=len(valid),
                   fewer_edges=sum(b[1]<a[1] for a,b in valid),
                   lower_nll=sum(b[3]<a[3] for a,b in valid),
                   more_context_cost=sum(b[4]>a[4] for a,b in valid))
        rows.append(row)
    total = sum(r["delta"] for r in rows)
    for r in rows:
        r.update(share=r["delta"]/total if total else None, mean_without_seed=(total-r["delta"])/2)
    return rows


def contrasts(paths=Results()):
    systems = defaultdict(list)
    for r in table(paths.controls / "systems.csv"):
        systems[r["stage"], r["name"]].append(r)
    rows = []
    kinds = {"luong_scaled":"scale", "pre":"architecture", "pre42":"norm order",
             "lstm":"cell + width", "large":"depth + FFN", "joint":"combined recipe",
             "ensemble":"ensemble", "transformer":"decoding", "rnn_attention":"decoding"}
    for stage, folder in (("controls", paths.controls), ("extension", paths.extension)):
        archive = read(folder/"paired.json")
        require(archive["draws"]==2000, folder)

        def resolve(label):
            if label.startswith("original_"):
                return systems["base", "transformer" if label=="original_greedy" else "rnn_attention"]
            if label.endswith("42"):
                return [r for r in systems[stage, label[:-2]] if r["seed"]=="42"]
            return systems[stage, label]

        for pair, ci in sorted(archive["comparisons"].items()):
            lhs, rhs = pair.split(" minus ")
            a, b = resolve(lhs), resolve(rhs)
            if lhs != "ensemble":
                require([x["seed"] for x in a]==[x["seed"] for x in b], pair)
            delta = mean(float(r["BLEU-4"]) for r in a) - mean(float(r["BLEU-4"]) for r in b)
            require(math.isclose(delta, ci["delta"], abs_tol=1e-7), pair)
            kind = kinds.get(lhs) or {"word":"tokenization", "unshared":"weight tying",
                                      "unsmoothed":"smoothing"}[rhs]
            rows.append(dict(stage=stage, comparison=pair, change=kind, left_n=len(a), right_n=len(b),
                             left_params=int(a[0]["parameters"]), right_params=int(b[0]["parameters"]),
                             delta=delta, low=ci["low"], high=ci["high"],
                             covers_zero=ci["low"]<=0<=ci["high"]))
    require(len(rows)==13, "paired intervals")
    return rows


def validation(paths=Results()):
    rows = table(paths.extension/"validation.csv")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"], r["mode"], r["policy"]].append(float(r["BLEU-4"]))
    require(len(rows)==65 and len(groups)==25, "validation coverage")
    frozen = read(paths.extension/"selection.json")["systems"]
    out = []
    for (name, mode, policy), values in sorted(groups.items()):
        spec = frozen[name if name=="ensemble" else name+"_42"]
        selected = (mode,policy)==(spec["mode"],spec["policy"])
        if selected:
            require(math.isclose(mean(values), spec["validation_bleu4"]), name)
        out.append(dict(name=name, mode=mode, policy=policy, n=len(values), selected=selected,
                        valid_bleu=mean(values), sd=stdev(values) if len(values)>1 else None,
                        vs_greedy=mean(values)-mean(groups[name,mode,"greedy"])))
    require(sum(r["selected"] for r in out)==4, "frozen selection")
    return out


def masks(paths=Results()):
    details = read(paths.base/"study/occlusion_cases.json")
    rows, totals = [], []
    keys = None
    for model, cases in sorted(details.items()):
        ids = [(x["index"], x["pair_sha256"], x["target_pos"], x["target"], x["positions"]) for x in cases]
        require(len(ids)==128 and (keys is None or keys==ids), model)
        keys = ids
        group = []
        for x in cases:
            w, d = x["weights"], x["logp_drop"]
            require(len(w)==len(d)==len(x["words"])==len(x["positions"])>=2, x["index"])
            i, j = w.index(max(w)), d.index(max(d))
            other = mean(d[:i]+d[i+1:])
            require((i,j)==(x["top"],x["strongest"]) and abs(d[i]-other-x["gap"])<1e-5, x["index"])
            group.append(dict(model=model, index=x["index"], target=x["target"],
                              peak=x["words"][i], peak_pos=x["positions"][i], weight=w[i], drop=d[i],
                              strongest=x["words"][j], strongest_pos=x["positions"][j],
                              strongest_weight=w[j], max_drop=d[j], margin=d[i]-other,
                              beats_mean=d[i]>other, exact=i==j, positive=d[i]>0))
        rows.extend(group)
        totals.append(dict(model=model, n=len(group), above_mean=sum(r["beats_mean"] for r in group),
                           exact=sum(r["exact"] for r in group), nonpositive=sum(not r["positive"] for r in group),
                           positive_exact=sum(r["exact"] and r["positive"] for r in group),
                           median_margin=median(r["margin"] for r in group)))
    return rows, totals


def translations(paths=Results()):
    records = read(paths.controls/"cases.json")
    scores = {k:read(paths.extension/f"bert/{k}.json") for k in ("joint_42","ensemble")}
    predictions = {k:read(paths.extension/f"test/{k}.json") for k in scores}
    reviews = []
    for x in records:
        i = x["index"]
        for k, p in predictions.items():
            require(p[i]["index"]==i and p[i]["pair_sha256"]==x["pair_sha256"]
                    and p[i]["prediction"]==x[k], (k,i))
        diff = scores["ensemble"][i]-scores["joint_42"][i]
        reviews.append(dict(index=i, category=x["category"], hits=x["ensemble_hits"]-x["single_hits"],
                            f1_delta=diff, opposite=diff*(x["ensemble_hits"]-x["single_hits"])<0,
                            single=x["joint_42"], ensemble=x["ensemble"]))
    return reviews


def bpe_groups(paths=Results()):
    # Partition on the word model output. This is descriptive, not a pre-treatment variable.
    rows = {}
    for name in ("word", "bpe"):
        folder = paths.controls / (name+"_42")
        preds = read(folder/"test.json")
        scores = read(folder/"semantic.json")["f1"]
        require(len(preds)==len(scores)==1000, name)
        rows[name] = list(zip(preds, scores, strict=True))
    groups = defaultdict(list)
    for i, ((w, a), (b, z)) in enumerate(zip(rows["word"], rows["bpe"], strict=True)):
        require(w["index"]==b["index"]==i and w["pair_sha256"]==b["pair_sha256"], i)
        groups["with_unk" if "<unk>" in w["prediction"] else "without_unk"].append((a,z))
    return [dict(word_output=label, n=len(v), word_f1=mean(a for a,b in v), bpe_f1=mean(b for a,b in v),
                 improved=sum(b>a for a,b in v), contribution_to_mean=sum(b-a for a,b in v)/1000)
            for label,v in sorted(groups.items())]


def efficiency(paths=Results()):
    rows = table(paths.controls/"averages.csv")
    for r in rows:
        # Point estimates only. Compare BLEU and deployed parameter count, not hardware latency.
        p, s = int(r["parameters"]), float(r["BLEU-4"])
        r["dominated_by"] = " ".join(x["stage"]+"/"+x["name"] for x in rows
                                     if int(x["parameters"])<=p and float(x["BLEU-4"])>=s
                                     and (int(x["parameters"])<p or float(x["BLEU-4"])>s))
    return sorted(rows, key=lambda r:int(r["parameters"]))


def build(paths=Results()):
    runs, curves = convergence(paths)
    detail, summary = masks(paths)
    return dict(runs=runs, curves=curves, luong=luong(paths), contrasts=contrasts(paths), validation=validation(paths),
                masks=detail, mask_summary=summary, translations=translations(paths), bpe=bpe_groups(paths),
                efficiency=efficiency(paths))


def serialize(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v, ".8f") if isinstance(v,float) else v for k,v in row.items()})
    return f.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Write tables and figures instead of verifying")
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    paths = Results(args.work)
    if args.out is None:
        args.out = paths.root/"depth"
    results = build(paths)
    if args.export:
        from depth_plots import render
        args.out.mkdir(parents=True, exist_ok=True)
        render(results, args.out)
    for name, rows in results.items():
        target = args.out / (name+".csv")
        content = serialize(rows)
        if args.export:
            target.write_text(content, encoding="utf-8-sig", newline="\n")
        else:
            require(target.read_text(encoding="utf-8-sig")==content, target)
        print(name, len(rows))


if __name__ == "__main__":
    main()
