"""Epoch-level recovery for new baseline runs. Keep the original protocol source frozen."""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"), str(ROOT/"code/extension")]
import torch
import train as base
from fit import save, read


def train_one(config, folder, data, meta, args):
    folder.mkdir(parents=True, exist_ok=True)
    source, target, sets = data
    device = torch.device(args.device)
    identity = dict(config=config, data=meta, smoke=args.smoke, max_len=args.max_len,
                    torch=str(torch.__version__), adapter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    code=read(folder.parent/"manifest.json")["code_sha256"])
    identity_file = folder/"identity.json"
    if identity_file.exists():
        if read(identity_file)!=identity:
            raise ValueError(f"Resume identity changed in {folder}. Use a new run directory.")
    elif any(folder.iterdir()):
        raise ValueError(f"Unversioned run in {folder}")
    save(identity_file, identity)
    if (folder/"validation.json").exists():
        if not (folder/"best.pt").is_file():
            raise FileNotFoundError(folder/"best.pt")
        return read(folder/"validation.json")
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    batches = base.loaders(sets, config["batch_size"], seed, args.smoke)
    model = base.make_model(config["model"],len(source),len(target),config["hidden"],config["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=2)
    save(folder/"config.json",config)
    save(folder/"vocab.json",dict(source=source.words,target=target.words))
    last = folder/"last.pt"
    history, bad, best, elapsed = [], 0, None, 0.
    if last.exists():
        ck = torch.load(last,map_location="cpu",weights_only=True)
        if ck["identity"]!=identity:
            raise ValueError(f"Wrong checkpoint in {folder}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, bad, best, elapsed = ck["history"], ck["bad"], ck["best"], ck["elapsed"]
        for k,b in batches.items():
            b.generator.set_state(ck["loaders"][k])
        random.setstate(ck["random"])
        torch.set_rng_state(ck["cpu"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(ck["gpu"],device)
        del ck
    start = time.perf_counter()
    while len(history)<config["epochs"] and bad<config["patience"]:
        e = len(history)+1
        base.sync(device)
        tick = time.perf_counter()
        loss, nll = base.epoch(model,batches["train"],device,opt,smoothing=config["label_smoothing"])
        base.sync(device)
        seconds = time.perf_counter()-tick
        valid, _ = base.epoch(model,batches["validation"],device)
        if not all(math.isfinite(v) for v in (loss,nll,valid)):
            raise FloatingPointError(f"{folder} epoch {e}")
        history.append(dict(epoch=e,train_loss=nll,smoothed_train_loss=loss,valid_loss=valid,
                            valid_perplexity=math.exp(min(valid,50)),train_seconds=seconds,
                            lr=opt.param_groups[0]["lr"]))
        if best is None or valid<best["loss"]:
            best = dict(epoch=e,loss=valid,weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
        scheduler.step(valid)
        # The checkpoint owns its best weights too. A crash between writes cannot mix epochs.
        save(last,dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                       scheduler=scheduler.state_dict(), history=history, bad=bad, best=best,
                       random=random.getstate(), cpu=torch.get_rng_state(),
                       gpu=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                       loaders={k:b.generator.get_state() for k,b in batches.items()},
                       elapsed=elapsed+time.perf_counter()-start))
        if bad==0:
            save(folder/"best.pt",best["weights"])
        save(folder/"history.json",history)
        print(folder.name,e,valid,flush=True)
    save(folder/"best.pt",best["weights"])
    save(folder/"history.json",history)
    model.load_state_dict(best["weights"])
    pred,refs,texts,attention = base.predict(model,batches["validation"],target,device,args.max_len)
    base.plots(history,folder,attention,source,target)
    base.save_predictions(folder/"validation_predictions.jsonl",pred,refs,texts)
    result = dict(config=config,parameters=sum(p.numel() for p in model.parameters()),
                  training_seconds=sum(r["train_seconds"] for r in history),
                  fit_seconds=elapsed+time.perf_counter()-start,best_epoch=best["epoch"],
                  best_valid_loss=best["loss"],validation=base.metrics(pred,refs),
                  processed_sizes={k:len(b.dataset) for k,b in batches.items()},data=meta)
    save(folder/"validation.json",result)
    return result


if __name__=="__main__":
    # Reuse the exact search, validation-only selection and test sequence in the legacy driver.
    base.train_one = train_one
    base.write_json = save
    base.main()
