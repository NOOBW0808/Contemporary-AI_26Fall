"""Matched Multi30k experiments for input feeding and Transformer depth/FFN width."""
import argparse
from pathlib import Path

import torch
from fit import ROOT, JointTransformer, batches, dataset, digest, epoch, pairs_hash, read, save, tokenizer
from feeding import FeedingGRU


SHAPES = {"base": (3, 768), "deep": (4, 768), "wide": (3, 1024), "both": (4, 1024)}
ARMS = (*SHAPES, "off", "on")
WORK = ROOT / "work/factors"


class NoFeedback(FeedingGRU):
    """Ignore the previous attentional output in both forward() and incremental search."""
    def decode(self, tokens, hidden, memory, pad, capture=False, feed=False):
        return super().decode(tokens, hidden, memory, pad, capture=capture, feed=False)


def build(arm):
    if arm in SHAPES:
        layers, ff = SHAPES[arm]
        return JointTransformer(layers=layers, ff=ff)
    return {"on": FeedingGRU, "off": NoFeedback}[arm]()


def fingerprint():
    paths = [Path(__file__), Path(__file__).with_name("fit.py"),
             Path(__file__).with_name("feeding.py"), ROOT / "code/models.py"]
    return digest(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in paths))


def train(root, arm, seed, data, shared, device):
    folder = root / f"{arm}_{seed}"
    torch.manual_seed(seed)
    model = build(arm).to(device)
    recurrent = arm not in SHAPES
    epochs, batch, warmup, keep = (40, 160, 800, 5) if recurrent else (20, 256, 300, 1)
    cfg = dict(shared, arm=arm, seed=seed, epochs=epochs, batch=batch, warmup=warmup,
               peak=.0015, smoothing=.1, keep=keep, shape= list(SHAPES[arm]) if not recurrent else None,
               parameters=sum(p.numel() for p in model.parameters()))
    config = folder / "config.json"
    if config.exists() and read(config) != cfg:
        raise ValueError(f"Run configuration changed in {folder}. Choose a new --work.")
    save(config, cfg)
    opt = torch.optim.AdamW(model.parameters(), betas=(.9, .98), weight_decay=.01,
                            fused=device.type == "cuda")
    resume = folder / "last.pt"
    history = []
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        del state
    for e in range(len(history) + 1, epochs + 1):
        tr = epoch(model, data[0], cfg, e, opt)
        va = epoch(model, data[1], cfg, e)
        history.append(dict(epoch=e, train=tr, valid=va, lr=opt.param_groups[0]["lr"]))
        top = sorted(history, key=lambda row: row["valid"]["nll"])[:keep]
        selected = {folder / f"epoch{r['epoch']}.pt" for r in top}
        current = folder / f"epoch{e}.pt"
        if current in selected:
            save(current, model.state_dict())
        save(resume, dict(model=model.state_dict(), opt=opt.state_dict(), history=history,
                          rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None))
        save(folder / "history.json", history)
        for old in folder.glob("epoch[0-9]*.pt"):
            if old not in selected:
                old.unlink()
        print(arm, seed, e, round(tr["nll"], 4), round(va["nll"], 4), round(tr["seconds"], 2), flush=True)
    top = sorted(history, key=lambda row: row["valid"]["nll"])[:keep]
    save(folder / "history.json", history)
    save(folder / "selection.json", {str(r["epoch"]): digest((folder / f"epoch{r['epoch']}.pt").read_bytes())
                                     for r in top})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/multi30k")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", type=torch.device, default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    raw = dataset(args.data)
    tok = tokenizer(raw["train"], args.work)
    data = [batches(raw[k], tok, args.device) for k in ("train", "validation")]
    shared = dict(source=fingerprint(), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if args.device.type == "cuda" else "cpu",
                  bf16=args.device.type == "cuda" and torch.cuda.is_bf16_supported(),
                  tokenizer=read(args.work / "tokenizer.json"), training=pairs_hash(raw["train"]),
                  validation=pairs_hash(raw["validation"]))
    print(shared, flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            train(args.work, arm, seed, data, shared, args.device)


if __name__ == "__main__":
    main()
