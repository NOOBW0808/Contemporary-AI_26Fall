"""Repeat the validation head study with independently trained joint Transformers."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "code/extension"
sys.path.insert(0, str(EXT))

import torch
from fit import dataset, digest, pairs_hash, read, save, tokenizer
from evaluate import joint_model
from head_ablation import run


def summarize(out, seeds):
    rows = []
    for seed in seeds:
        path = out / f"s{seed}"
        base = read(path / "baseline.json")
        restored = read(path / "restored.json")
        assert restored == dict(identical=True, nll=base["nll"], bleu4=base["bleu4"])
        assert len(base["profile"]) == 36
        for key, profile in base["profile"].items():
            kind, layer, head = key.split("_")
            masked = read(path / f"{key}.json")
            changed = sum(a != b for a, b in zip(base["predictions"], masked["predictions"], strict=True))
            rows.append(dict(seed=seed, kind=kind, layer=layer, head=head, **profile,
                             baseline=base["bleu4"], masked=masked["bleu4"],
                             drop=base["bleu4"] - masked["bleu4"], nll=base["nll"],
                             masked_nll=masked["nll"], delta_nll=masked["nll"] - base["nll"],
                             changed=changed))
    table = out.parent / "heads.csv"
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} interventions; all baselines restored. {table}")
    for kind in ("encoder", "decoder", "cross"):
        group = [r for r in rows if r["kind"] == kind]
        print(kind, {k: round(mean(r[k] for r in group), 5) for k in ("drop", "delta_nll", "changed")})


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the consistency checks.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/multi30k")
    p.add_argument("--work", type=Path, default=ROOT / "work/reproduce_heads")
    p.add_argument("--joint", type=Path, help="Reuse a completed fit.py run instead of training.")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, help="Training epochs per seed (default 40).")
    a = p.parse_args()
    if a.joint and a.epochs is not None:
        p.error("--epochs applies only to new training.")
    if (a.epochs is not None and a.epochs < 5) or len(set(a.seeds)) != len(a.seeds):
        p.error("Use at least five epochs and distinct seeds.")
    work = a.work.resolve()
    if work == ROOT or work.is_relative_to(ROOT / "results") or work.is_relative_to(a.data.resolve()):
        p.error("Choose a separate work directory.")
    a.pieces = (a.joint or work / "joint").resolve()
    a.weights, a.out = work / "averages", work / "heads"
    if not a.joint:
        subprocess.run([sys.executable, "-B", str(EXT / "fit.py"), "--data", str(a.data.resolve()),
                        "--device", a.device, "--work", str(a.pieces), "--epochs", str(a.epochs or 40),
                        "--seeds", *map(str, a.seeds)], check=True)
    elif not (a.pieces / "joint.model").is_file():
        p.error("--joint must contain a completed run with joint.model.")
    torch.set_num_threads(3)
    raw = dataset(a.data)
    tok = tokenizer(raw["train"], a.pieces)
    valid = pairs_hash(raw["validation"])
    a.device = torch.device(a.device)
    for seed in a.seeds:
        net, meta = joint_model(a.pieces, seed, "avg5", "cpu", valid)
        path = a.weights / f"avg{seed}.pt"
        save(path, net.state_dict())
        save(path.with_suffix(".json"), dict(seed=seed, files=meta["checkpoints"], validation=valid,
                                            digest=digest(path.read_bytes()), tokenizer=meta["config"]["tokenizer"]))
        del net
        run(a, seed, raw["validation"], tok)
    summarize(a.out, a.seeds)


if __name__ == "__main__":
    main()
