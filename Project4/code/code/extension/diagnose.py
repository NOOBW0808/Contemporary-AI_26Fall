"""Validation-only attention intervention and cache measurement on fixed checkpoints."""
import argparse
from pathlib import Path
import statistics

import torch
from torch.nn.utils.rnn import pad_sequence

from evaluate import inputs, joint_model, translate
from fit import ROOT, dataset, pairs_hash, read, save, tokenizer, digest
from data import Vocab
from models import make_model


@torch.inference_mode()
def diagnose(folder, name, data, vocabs):
    src, tgt = vocabs
    cfg = read(folder/"config.json")
    if cfg["model"] != name or cfg["seed"] != 42:
        raise ValueError("Expected the seed 42 attention model")
    if read(folder/"vocab.json") != dict(source=src.words, target=tgt.words):
        raise ValueError("Wrong vocabulary")
    net = make_model(name, len(src), len(tgt), cfg["hidden"], cfg["dropout"]).eval()
    net.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True))
    rows = []
    for start in range(0, len(data), 32):
        part = data[start:start+32]
        x = pad_sequence([src.encode(s) for s in part["de"]], batch_first=True)
        y = pad_sequence([tgt.encode(s) for s in part["en"]], batch_first=True)
        labels = y[:, 1:]
        valid = labels.ge(4)
        memory, initial = net.encode(x)
        queries, _ = net.dec(net.tgt_emb(y[:, :-1]), initial)
        context, weights = net.attn(queries, memory, x.eq(0))

        def likelihood(features):
            fused = torch.tanh(net.combine(torch.cat([queries, features], -1)))
            logits = net.output(torch.tanh(net.projection(fused)))
            return logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

        correct = likelihood(context)
        # Keep the decoder's initial state, replace only the context for each target position.
        avg = (memory * x.ne(0).unsqueeze(-1)).sum(1) / x.ne(0).sum(1, keepdim=True)
        uniform = likelihood(avg[:, None].expand_as(context))
        masked = likelihood(torch.zeros_like(context))
        peak = weights.argmax(-1)
        boundary = x.gather(1, peak).eq(3) | peak.eq(0)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1) / x.ne(0).sum(1, keepdim=True).log()
        for i, mask in enumerate(valid):
            if not mask.any():
                continue
            rows.append(dict(index=start+i, tokens=int(mask.sum()), boundary=int(boundary[i, mask].sum()),
                             entropy_sum=float(entropy[i, mask].sum()), nll_sum=float(-correct[i, mask].sum()),
                             uniform_delta_sum=float((correct-uniform)[i, mask].sum()),
                             zero_delta_sum=float((correct-masked)[i, mask].sum())))
    n = sum(r["tokens"] for r in rows)
    summary = {k: sum(r[k] for r in rows)/n for k in rows[0] if k not in ("tokens", "index")}
    return dict(tokens=n, sentences=len(rows), per_token=summary, rows=rows,
                checkpoint=digest((folder/"best.pt").read_bytes()))


def benchmark(args, raw, tok):
    model, meta = joint_model(args.work, 42, "avg5", torch.device("cpu"), pairs_hash(raw["validation"]))
    # Both paths need vocabulary logits at the last position only. Avoid attributing
    # the cost of a redundant full-prefix vocabulary projection to the KV cache.
    def only_last(module, args):
        return (args[0][:, -1:],)
    model.output.register_forward_pre_hook(only_last)
    src, decode = inputs(raw["validation"].select(range(128)), tok, None, "joint")
    for mode in (True, False):
        translate([model], src[:16], decode, ["beam"], cached=mode)
    records = []
    ref = None
    for mode in [False, True, True, False, False, True]:
        out, seconds = translate([model], src, decode, ["beam"], cached=mode)
        current = out["beam"]
        if ref is None:
            ref = current
        records.append(dict(cached=mode, seconds=seconds, different=sum(x!=y for x, y in zip(current, ref)),
                            translations=digest("\n".join(current).encode())))
    full, cache = [statistics.median(r["seconds"] for r in records if r["cached"] == mode)
                   for mode in (False, True)]
    return dict(device="cpu", threads=torch.get_num_threads(), samples=len(src), width=8,
                projection="last position only, both paths",
                checkpoints=meta["checkpoints"], trials=records, full_median=full, cached_median=cache,
                speedup=full/cache)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"data/multi30k")
    p.add_argument("--work", type=Path, default=ROOT/"work/joint")
    p.add_argument("--base", type=Path, default=ROOT/"work/full")
    p.add_argument("--out", type=Path, default=ROOT/"work/evaluation")
    a = p.parse_args()
    torch.set_num_threads(4)
    raw = dataset(a.data)
    tok = tokenizer(raw["train"], a.work)
    vocabs = tuple(Vocab(raw["train"][k]) for k in ("de", "en"))
    for name in ("luong", "rnn_attention"):
        runs = read(a.base/"selected_runs.json")[name]
        folder = a.base/next(Path(s).name for s in runs if Path(s).name.endswith("seed42"))
        result = diagnose(folder, name, raw["validation"], vocabs)
        save(a.out/f"diagnostic_{name}.json", result)
        print(name, result["tokens"], result["per_token"], flush=True)
    result = benchmark(a, raw, tok)
    save(a.out/"speed.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
