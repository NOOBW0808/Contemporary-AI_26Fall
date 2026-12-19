"""Recompute comparable scores, validate runs and build a combined index."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

from controls import PLAN, build, encoding, source
from fit import ROOT, read, save, digest, dataset, pairs_hash
from evaluate import lexical
from data import metrics
from audit import baseline_predictions, aligned, check_values, paired, write_table
from error_analysis import evidence

from layout import METRICS, REPEATS, Results, result_arguments


def previous(raw, hashes, paths):
    rows = []
    refs = raw["test"]["en"]
    summary = read(paths.base/"summary.json")
    for name, folders in paths.selected().items():
        for path in folders:
            cfg = read(path/"validation.json")["config"]
            assert cfg["model"] == name
            seed = cfg["seed"]
            hyp = baseline_predictions(path, hashes)
            origin = read(path/"test.json")
            scores = lexical(hyp,refs)
            scores["BERTScore-F1"] = origin["BERTScore-F1"]
            rows.append(index("base",name,seed,"greedy",summary[name]["parameters"],scores,origin))
    ext = paths.extension
    specs = read(ext/"selection.json")["systems"]
    for key, value in read(ext/"test.json")["systems"].items():
        spec = specs[key]
        scores = value["scores"]
        rows.append(index("extension",key if key=="ensemble" else spec["family"],"-".join(map(str,spec["seeds"])),
                          spec["mode"]+"_"+spec["policy"],value["parameters"],scores,value["original_protocol"]))
    assert len(rows)==24
    return rows


def index(stage, name, seed, policy, params, scores, original):
    return dict(stage=stage, name=name, seed=seed, decoder=policy, parameters=params,
                **{k:scores[k] for k in METRICS},nltk_bleu4=original["BLEU-4"],regex_rouge=original["ROUGE-L"])


def recompute(folder, raw, hashes, system, seed, fingerprint):
    meta = read(folder/"lock.json")
    cfg, log = meta["config"], meta["history"]
    assert cfg["name"]==system and cfg["seed"]==seed and cfg["codec"]==encoding(system)
    assert cfg["epochs"]==len(log)==20 and cfg["source"]==fingerprint
    assert cfg["batch"]==256 and cfg["warmup"]==300 and cfg["peak"]==.0015
    assert cfg["smoothing"]==(0 if system=="unsmoothed" else .1)
    assert cfg["training"]==cfg["tokenizer"]["train"]==pairs_hash(raw["train"])
    assert cfg["validation"]==pairs_hash(raw["validation"])
    assert cfg["parameters"]==sum(p.numel() for p in build(system,cfg["sizes"]).parameters())
    assert [r["epoch"] for r in log]==list(range(1,21))
    assert meta["selected"]["epoch"]==min(log,key=lambda r:r["valid"]["nll"])["epoch"]
    assert len(bytes.fromhex(meta["selected"]["weights"]))==32
    for key in ("train","valid"):
        assert len({r[key]["tokens"] for r in log})==1
        assert all(0<r[key]["seconds"] and math.isfinite(r[key]["nll"]) for r in log)
    scores = read(folder/"scores.json")
    assert scores["source"]==digest(Path(__file__).with_name("score_controls.py").read_bytes())
    assert (scores["decoding"],scores["limit"],scores["batch"])==("greedy",60,64)
    for key in ("validation","test"):
        split = raw[key]
        assert scores[key]["pairs"]==pairs_hash(split)
        hyp = aligned(folder/f"{key}.json",hashes[key])
        check_values(scores[key]["scores"],lexical(hyp,split["en"]))
        check_values(scores[key]["original"],metrics(hyp,split["en"]))
    f = read(folder/"semantic.json")
    assert "microsoft/deberta-large-mnli" in f["signature"] and len(f["f1"])==1000
    assert abs(mean(f["f1"])-f["mean"])<1e-6
    values = dict(scores["test"]["scores"],**{"BERTScore-F1":f["mean"]})
    details = dict(epoch=meta["selected"]["epoch"],seconds=sum(r["train"]["seconds"] for r in log),
                   valid_nll=min(r["valid"]["nll"] for r in log),valid_bleu4=scores["validation"]["scores"]["BLEU-4"],
                   test_seconds=scores["test"]["seconds"])
    if system.startswith("luong"):
        diag = read(folder/"attention.json")
        stats = [sum(c) for c in zip(*diag["rows"])]
        assert len(diag["rows"])==1014 and diag["positions"]==stats[0]==13146
        for k,x in zip(("boundary","entropy","nll","zero_delta"),stats[1:],strict=True):
            assert math.isclose(diag[k],x/stats[0])
            details[k]=diag[k]
    return index("controls",system,seed,"greedy",cfg["parameters"],values,scores["test"]["original"]),details,hyp


def check_table(path, rows, export):
    if export:
        write_table(path,rows)
    with path.open(encoding="utf-8-sig",newline="") as handle:
        saved = list(csv.DictReader(handle))
    for row,s in zip(rows,saved,strict=True):
        for k,v in row.items():
            if isinstance(v,float):
                assert math.isclose(float(s[k]),v,abs_tol=1e-8), (path,k)
            else:
                assert s[k]==str(v), (path,k)


def audit(out,raw,export,paths=Results(),standalone=False):
    hashes = {k:[digest((s+"\0"+t).encode()) for s,t in zip(raw[k]["de"],raw[k]["en"])]
              for k in ("validation","test")}
    rows = [] if standalone else previous(raw,hashes["test"],paths)
    fingerprint = source()
    runs, groups = [], defaultdict(list)
    for system in PLAN:
        for seed in ([42,43,44] if system in REPEATS else [42]):
            row, detail, hyp = recompute(out/f"{system}_{seed}",raw,hashes,system,seed,fingerprint)
            runs.append(dict(row,**detail))
            rows.append(row)
            groups[system].append(hyp)
    assert len(runs)==19 and len(rows)==(19 if standalone else 43)
    index_dir = out/"standalone" if standalone else out
    if export:
        index_dir.mkdir(parents=True,exist_ok=True)
    check_table(index_dir/"systems.csv",rows,export)
    for r in runs:
        for k in ("boundary","entropy","nll","zero_delta"):
            r.setdefault(k,"")
    check_table(out/"controls.csv",runs,export)
    averages = []
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["stage"],r["name"]].append(r)
    for (stage,name), group in by_model.items():
        av = {k:mean(r[k] for r in group) for k in METRICS}
        averages.append(dict(stage=stage,name=name,parameters=group[0]["parameters"],n=len(group),**av,
                       sd_bleu4=stdev(r["BLEU-4"] for r in group) if len(group)>1 else ""))
    check_table(index_dir/"averages.csv",averages,export)
    if not standalone:
        errors,lengths,cases = evidence(raw,paths)
        check_table(out/"errors.csv",errors,export)
        check_table(out/"length.csv",lengths,export)
        if export:
            save(out/"cases.json",cases)
        assert read(out/"cases.json")==cases
    parity = read(out/"parity.json")["rows"]
    assert {(r["norm"],r["seed"]) for r in parity}=={(n,s) for n in ("pre","post") for s in (42,43,44)}
    assert all(max(r["max_abs"].values())<1e-10 for r in parity)
    groups["pre42"] = [groups["pre"][0]]
    groups["gru42"] = [groups["gru"][0]]
    diffs = paired(groups,raw["test"]["en"],[
        ("luong_scaled","luong_raw"),("pre","gru"),("pre42","post"),("lstm","gru42"),
        ("bpe","word"),("bpe","unshared"),("bpe","unsmoothed"),("large","bpe")])
    if export:
        save(out/"paired.json",diffs)
    check_values(read(out/"paired.json"),diffs)
    print(f"OK: 19 runs, 380 epochs, 38 prediction sets, 19 F1 means, {len(rows)} indexed systems, 8 paired comparisons.")
    for row in averages:
        if row["stage"]=="controls":
            print(row["name"],row["n"],round(row["BLEU-4"],3),round(row["BERTScore-F1"],4))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data/multi30k")
    p.add_argument("--standalone", action="store_true", help="Index only the control group")
    p.add_argument("--export",action="store_true")
    a, paths = result_arguments(p, "controls")
    audit(a.out,dataset(a.data),a.export,paths,a.standalone)
