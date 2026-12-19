"""Generate reproducible diagnostic counts and paired examples from archived translations."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from fit import ROOT, dataset, digest, read, save
from data import tokens
from audit import aligned, write_table, baseline_predictions
from layout import Results, result_arguments
from evaluate import lexical

GROUPS = {
    "number": "two three four five six seven eight nine ten eleven twelve",
    "color": "red brown green blue black white yellow purple orange pink gray silver",
    "person": "man woman child boy girl lady baby person player rider worker",
    "object": "dog cat horse ball bike car bus train guitar table chair hat shirt jacket umbrella surfboard skateboard"
}
ALIASES = dict(zip("men women children people ladies babies bicycle bicycles grey".split(),
                   "man woman child person lady baby bike bike gray".split()))
for w in GROUPS["person"].split()+GROUPS["object"].split():
    ALIASES.setdefault(w+"s",w)
ALIASES.update({"buses":"bus",**{str(i):w for i,w in enumerate(GROUPS["number"].split(),2)}})


def tags(words, key):
    lex = set(GROUPS[key].split())
    return Counter(ALIASES.get(w,w) for w in words if ALIASES.get(w,w) in lex)


def trigram(words):
    triples = list(zip(words,words[1:],words[2:]))
    return len(triples)>len(set(triples))


def evidence(raw, paths=Results()):
    ext = paths.extension
    selected = paths.selected()
    refs = list(raw["test"]["en"])
    keys = [digest((s+"\0"+r).encode()) for s,r in zip(raw["test"]["de"],refs)]
    counts = Counter(w for s in raw["train"]["en"] for w in tokens(s) if w.isalpha())
    groups = {}
    for family in ("rnn","rnn_attention","transformer"):
        for seed, path in zip((42,43,44), selected[family], strict=True):
            groups[f"{family}_{seed}"] = baseline_predictions(path, keys)
    for key in ["joint_42","joint_43","joint_44","ensemble"]:
        groups[key] = aligned(ext/"test"/(key+".json"),keys)
    refwords = [tokens(s) for s in refs]
    tables, distributions = [], []
    for key,hyps in groups.items():
        pred = [tokens(s) for s in hyps]
        row = dict(system=key,unknown=sum("<unk>" in s for s in hyps),
                   repeated=sum(trigram(s) for s in pred),
                   short=sum(len(h)<.7*len(r) for h,r in zip(pred,refwords)))
        for category in (*GROUPS,"rare"):
            def extract(words):
                if category=="rare":
                    return Counter(w for w in words if w.isalpha() and 1<=counts[w]<=5)
                return tags(words,category)
            target = [extract(r) for r in refwords]
            hits = sum((a & extract(b)).total() for a,b in zip(target,pred))
            total = sum(a.total() for a in target)
            row.update({category+"_ref":total, category+"_hits":hits,category+"_recall":round(100*hits/total,3)})
        tables.append(row)
        for lo,hi in ((1,10),(11,15),(16,1000)):
            ix = [i for i,s in enumerate(raw["test"]["de"]) if lo<=len(s.split())<=hi]
            scores = lexical([hyps[i] for i in ix],[refs[i] for i in ix])
            distributions.append(dict(system=key,min_words=lo,samples=len(ix),**scores))
    # Include both signs. Pick the first three eligible examples for each direction and category.
    cases = []
    for category in GROUPS:
        for direction in ("gain","loss"):
            n = 0
            for i,ref in enumerate(refwords):
                target = tags(ref,category)
                def hits(name):
                    return (target & tags(tokens(groups[name][i]),category)).total()
                single, ensemble = hits("joint_42"), hits("ensemble")
                if (ensemble-single)*(1 if direction=="gain" else -1)<=0:
                    continue
                cases.append(dict(index=i,pair_sha256=keys[i],category=category,direction=direction,
                                  reference_terms=dict(target),single_hits=single,ensemble_hits=ensemble,
                                  **{k:groups[k][i] for k in ("rnn_42","rnn_attention_42","transformer_42","joint_42","ensemble")}))
                n+=1
                if n==3:
                    break
    return tables, distributions, cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"data/multi30k")
    p.add_argument("--show",action="store_true",help="Display cases with original pairs locally")
    a, paths = result_arguments(p, "controls")
    raw = dataset(a.data)
    rows, groups, cases = evidence(raw, paths)
    a.out.mkdir(parents=True,exist_ok=True)
    write_table(a.out/"errors.csv",rows)
    write_table(a.out/"length.csv",groups)
    save(a.out/"cases.json",cases)
    for family in ("rnn","rnn_attention","transformer","joint","ensemble"):
        subset = [r for r in rows if r["system"].rsplit("_",1)[0]==family]
        print(family,{k:round(mean(r[k] for r in subset),2) for k in rows[0] if k.endswith("recall") or k in ("unknown","short","repeated")})
    if a.show:
        for c in cases:
            print(c["index"],raw["test"][c["index"]],c["joint_42"],c["ensemble"])


if __name__=="__main__":
    main()
