"""Reconstruct optimizer steps and tuning decisions from the frozen training logs."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict
from depth import Results, ROOT, read, table, histories, convergence, require, serialize


def budgets(paths):
    summary, points = convergence(paths)
    by_log = defaultdict(list)
    for r in points:
        by_log[r["log"]].append(r)
    rows, trajectory, tuning = [], [], []
    for info, (stage, path, name, seed, batch, log, use) in zip(summary, histories(paths), strict=True):
        seq = by_log[path.relative_to(paths.root).as_posix()]
        require(info["log"] == seq[0]["log"], path)
        if stage == "base":
            meta = read(path.with_name("validation.json"))
            count = meta["processed_sizes"]["train"]
            params = meta["parameters"]
            seconds = sum(x["train_seconds"] for x in log)
            # Same corpus and word segmentation as the separate-vocabulary controls.
            token_counts = [read(paths.controls/"gru_42/lock.json")["history"][0]["train"]["tokens"]]*len(log)
            env = read(paths.base/"environment.json")
            device = env["gpu"] if env["device"].startswith("cuda") else env["device"]
            origin = "word count reconstructed"
        else:
            cfg = read(path)["config"]
            count = 29000
            params = cfg["parameters"]
            seconds = sum(x["train"]["seconds"] for x in log)
            token_counts = [x["train"]["tokens"] for x in log]
            device = cfg["device"]
            origin = "logged"
        require(count==29000 and len(set(token_counts))==1, path)
        steps = math.ceil(count/batch)
        best = info["best_epoch"]
        minimum = info["best_valid"]
        near = next(x["epoch"] for x in seq if x["valid"]<=1.01*minimum)
        changes = [x["epoch"] for x,y in zip(seq[1:],seq) if x["lr"]!=y["lr"]]
        key = dict(stage=stage, name=name, seed=seed, run=info["log"])
        for x in seq:
            trajectory.append(dict(**key, epoch=x["epoch"], updates=x["epoch"]*steps,
                                   tokens=x["epoch"]*token_counts[0], train=x["train"],
                                   valid=x["valid"], grad=x["grad"], end_lr=x["lr"]))
        def rate(i,j):
            if i<1 or j>len(seq) or i>=j:
                return None
            return 1000*(seq[j-1]["valid"]-seq[i-1]["valid"])/((j-i)*steps)
        n = len(seq)
        rows.append(dict(**key, use=use, parameters=params, batch=batch, epochs=n,
                         steps_epoch=steps, updates=steps*n, best=best, best_step=steps*best,
                         near=near, near_step=near*steps, tokens_epoch=token_counts[0],
                         tokens=sum(token_counts), origin=origin, train_seconds=seconds, device=device,
                         early=rate(1,5), middle=rate(5,n-5), late=rate(n-5,n),
                         min_valid=minimum, final_minus_best=info["rebound"],
                         train_last5=info["train_last5"], valid_last5=info["valid_last5"],
                         lr_first=seq[0]["lr"], lr_last=seq[-1]["lr"],
                         grad_first=seq[0]["grad"], grad_last=seq[-1]["grad"]))
        if stage=="base" and seed==42 and name in ("rnn","transformer"):
            tuning.append(dict(**key, initial_lr=meta["config"]["lr"], best=best,
                               valid_nll=minimum, original_valid_bleu=meta["validation"]["BLEU-4"],
                               lr_changes=" ".join(map(str,changes)), final_lr=seq[-1]["lr"],
                               selected=use=="best"))
    spreads = []
    groups = defaultdict(list)
    for x in rows:
        if x["use"]!="validation only":
            groups[x["stage"],x["name"]].append(x["run"])
    for (stage,name), group in groups.items():
        if len(group)<2:
            continue
        for batch in zip(*(by_log[p] for p in group)):  # Only epochs shared by all seeds.
            vals = [r["valid"] for r in batch]
            spreads.append(dict(stage=stage,name=name,epoch=batch[0]["epoch"],n=len(vals),
                                mean=mean(vals),sd=stdev(vals),minimum=min(vals),maximum=max(vals)))
    return dict(budget=rows, steps=trajectory, learning_rate=tuning, variation=spreads)


def scores(paths):
    rows = table(paths.controls/"averages.csv")
    lines = ["| 批次 | 模型 | 参数 M | 系统数 | BLEU-1 | BLEU-2 | BLEU-4 ± SD | ROUGE-L | BERTScore F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        sd = f" ± {float(r['sd_bleu4']):.2f}" if r["sd_bleu4"] else ""
        fields = [r["stage"], r["name"].replace("_",r"\_"), f"{int(r['parameters'])/1e6:.2f}", r["n"],
                  f"{float(r['BLEU-1']):.2f}",f"{float(r['BLEU-2']):.2f}",
                  f"{float(r['BLEU-4']):.2f}{sd}", f"{float(r['ROUGE-L']):.2f}",
                  f"{float(r['BERTScore-F1']):.4f}"]
        lines.append("| "+" | ".join(fields)+" |")
    return "\n".join(lines)


def check_tokens(data, paths):
    import sys
    sys.path.insert(0,str(ROOT/"code"))
    from data import tokens
    from datasets import load_from_disk
    train = load_from_disk(str(data))["train"]
    n = sum(len(tokens(s))+1 for s in train["en"])
    require(n==read(paths.controls/"gru_42/lock.json")["history"][0]["train"]["tokens"], "target token count")
    print("Recounted baseline target tokens per epoch", n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",action="store_true")
    p.add_argument("--data",type=Path)
    p.add_argument("--work",type=Path)
    a = p.parse_args()
    paths = Results(a.work)
    if a.data:
        check_tokens(a.data, paths)
    out = paths.root/"analysis"
    if a.export:
        out.mkdir(exist_ok=True)
    for name, rows in budgets(paths).items():
        path = out/(name+".csv")
        body = serialize(rows)
        if a.export:
            path.write_text(body,encoding="utf-8-sig",newline="\n")
        else:
            require(path.read_text(encoding="utf-8-sig")==body,path)
        print(name,len(rows))
    if paths.work:
        doc = out/"scores.md"
        body = scores(paths)+"\n"
        if a.export:
            doc.write_text(body, encoding="utf-8")
        else:
            require(doc.read_text(encoding="utf-8")==body,doc)
        return
    doc = ROOT/"ANALYSIS.md"
    start, end = "<!-- scores -->", "<!-- /scores -->"
    if doc.exists() or not a.export:
        original = doc.read_text(encoding="utf-8")
        before, tail = original.split(start)
        _, after = tail.split(end)
        body = before+start+"\n"+scores(paths)+"\n"+end+after
        if a.export:
            doc.write_text(body,encoding="utf-8")
        else:
            require(original==body,doc)


if __name__=="__main__":
    main()
