"""Train the input-feeding BiGRU under the joint Transformer training budget."""
import argparse
from pathlib import Path
import torch
from fit import ROOT, batches, epoch, dataset, tokenizer, digest, pairs_hash, read, save
from feeding import FeedingGRU


def train(folder, sets, seed, tok, raw, device, epochs):
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = FeedingGRU().to(device)
    cfg = dict(seed=seed, model='bigru_bpe_feed', batch=160, peak=.0015, warmup=800,
               epochs=epochs, smoothing=.1, bf16=device.type=='cuda' and torch.cuda.is_bf16_supported(),
               torch=str(torch.__version__), device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
               tokenizer=tok, training=pairs_hash(raw['train']), validation=pairs_hash(raw['validation']),
               parameters=sum(p.numel() for p in net.parameters()),
               source=digest(b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                                      for k in ('feeding','train_feeding','fit'))))
    assert 6000000 <= cfg['parameters'] <= 6500000
    if (folder/'config.json').exists() and read(folder/'config.json') != cfg:
        raise ValueError(f'Run configuration changed in {folder}')
    save(folder/'config.json',cfg)
    opt = torch.optim.AdamW(net.parameters(),betas=(.9,.98),weight_decay=.01,fused=device.type=='cuda')
    last = folder/'last.pt'
    hist = []
    if last.exists():
        state = torch.load(last,weights_only=True,map_location='cpu')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        hist = state['history']
        torch.set_rng_state(state['rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(state['cuda'])
        del state
    print(seed, cfg, flush=True)
    for e in range(len(hist)+1,epochs+1):
        tr = epoch(net,sets[0],cfg,e,opt)
        va = epoch(net,sets[1],cfg,e)
        hist.append(dict(epoch=e,train=tr,valid=va,lr=opt.param_groups[0]['lr']))
        top = sorted(hist,key=lambda h:h['valid']['nll'])[:5]
        keep = {folder/f"epoch{h['epoch']}.pt" for h in top}
        new = folder/f'epoch{e}.pt'
        if new in keep:
            save(new,net.state_dict())
        save(last,dict(model=net.state_dict(),opt=opt.state_dict(),history=hist,rng=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None))
        save(folder/'history.json',hist)
        for old in folder.glob('epoch[0-9]*.pt'):
            if old not in keep:
                old.unlink()
        print(seed,e,round(tr['nll'],4),round(va['nll'],4),round(tr['seconds'],2),flush=True)
    selected = sorted(hist,key=lambda h:h['valid']['nll'])[:5]
    save(folder/'selection.json',[dict(epoch=h['epoch'],sha256=digest(
        (folder/f"epoch{h['epoch']}.pt").read_bytes())) for h in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    parser.add_argument('--work',type=Path,default=ROOT/'work/feeding')
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--device',type=torch.device,default='cuda')
    a=parser.parse_args()
    torch.set_num_threads(3)
    raw=dataset(a.data)
    tok=tokenizer(raw['train'],a.work)
    sets=[batches(raw[k],tok,a.device) for k in ('train','validation')]
    for seed in a.seeds:
        train(a.work/f's{seed}',sets,seed,read(a.work/'tokenizer.json'),raw,a.device,a.epochs)


if __name__=='__main__':
    main()
