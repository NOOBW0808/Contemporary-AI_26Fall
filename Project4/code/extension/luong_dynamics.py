"""Paired Luong training trajectories. The test set is never scored here."""
import argparse
from pathlib import Path
import math
import torch
from torch.nn.utils.rnn import pad_sequence
from sacrebleu.metrics import BLEU
from fit import ROOT, dataset, digest, epoch, pairs_hash, read, save
from controls import build, prepare, source
from data import Vocab
from score_controls import generate


@torch.inference_mode()
def diagnose(net, split, vocab, device, scaled):
    """FP32 validation conditional on known target words, excluding special symbols."""
    rows = []
    for i in range(0,len(split),32):
        part = split[i:i+32]
        src,tgt = [pad_sequence([v.encode(s) for s in part[k]],batch_first=True).to(device)
                   for k,v in zip(('de','en'),vocab)]
        mem,h = net.encode(src)
        y,_ = net.dec(net.tgt_emb(tgt[:,:-1]),h)
        ctx,w = net.attn(y,mem,src.eq(0))
        logits = y @ net.attn.key(mem).transpose(1,2)
        keys = src.ne(0)[:,None,:]
        count = keys.sum(-1)
        mu = (logits*keys).sum(-1)/count
        var = ((logits-mu[:,:,None]).square()*keys).sum(-1)/count
        effective = logits / math.sqrt(y.size(-1)) if scaled else logits
        torch.testing.assert_close(effective.masked_fill(~keys,-torch.inf).softmax(-1),
                                   w,atol=2e-5,rtol=2e-4)
        actual_var = var/y.size(-1) if scaled else var
        gold = tgt[:,1:]
        valid = gold.ge(4)
        def nll(context):
            fused = net.combine(torch.cat((y,context),-1)).tanh()
            scores = net.output(net.projection(fused).tanh())
            return -scores.log_softmax(-1).gather(-1,gold.unsqueeze(-1)).squeeze(-1)
        normal = nll(ctx)
        delta = nll(torch.zeros_like(ctx))-normal
        peak = w.argmax(-1)
        bos,eos = peak.eq(0),src.gather(1,peak).eq(3)
        ent = -(w*w.clamp_min(1e-20).log()).sum(-1)/count.log()
        values = [var,actual_var,ent,bos,eos,w.amax(-1),normal,delta]
        rows.extend(torch.stack([valid.sum(1),*((x*valid).sum(1) for x in values)],1).tolist())
    totals = [sum(x) for x in zip(*rows)]
    names = ('raw_variance','variance','entropy','bos','eos','peak','word_nll','zero_delta')
    assert totals[0]==13146
    stats = dict(zip(names,(v/totals[0] for v in totals[1:]),strict=True))
    return dict(positions=int(totals[0]),**stats,boundary=stats['bos']+stats['eos']),rows


def train(name,seed,a,vocab,data,raw):
    key = f'{name}_{seed}'
    out,work = a.out/key,a.work/key
    torch.manual_seed(seed)
    net = build(name,list(map(len,vocab)))
    init = digest(b''.join(p.detach().numpy().tobytes() for p in net.parameters()))
    net.to(a.device)
    cfg = dict(name=name, seed=seed, batch=256, warmup=300, peak=.0015, epochs=20, smoothing=.1,
               bf16=a.device.type=='cuda' and torch.cuda.is_bf16_supported(), init=init,
               training=pairs_hash(raw['train']),validation=pairs_hash(raw['validation']),
               source=source(), script=digest(Path(__file__).read_bytes()),torch=str(torch.__version__),
               device=torch.cuda.get_device_name(a.device) if a.device.type=='cuda' else 'cpu',
               parameters=sum(p.numel() for p in net.parameters()))
    if (out/'config.json').exists():
        assert cfg==read(out/'config.json')
    save(out/'config.json',cfg)
    opt = torch.optim.AdamW(net.parameters(),betas=(.9,.98),weight_decay=.01,fused=a.device.type=='cuda')
    last = work/'last.pt'
    hist = []
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=True)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        hist=state['history']
        torch.set_rng_state(state['rng'])
        if a.device.type=='cuda':
            torch.cuda.set_rng_state(state['cuda'])
        del state
    norms = []
    def record(grad):
        norms.append(grad.detach().float().norm())
    net.attn.key.weight.register_hook(record)
    valid = raw['validation']
    refs = [t.lower() for t in valid['en']]
    metric = BLEU(tokenize='13a')
    for e in range(len(hist)+1,21):
        norms.clear()
        tr = epoch(net,data[0],cfg,e,opt)
        va = epoch(net,data[1],cfg,e)
        assert len(norms)==math.ceil(len(raw['train'])/cfg['batch'])
        diag,rows = diagnose(net,valid,vocab,a.device,name=='luong_scaled')
        hyp,_ = generate(net,valid,vocab,a.device)
        bleu = metric.corpus_score([s.lower() for s in hyp],[refs]).score
        diag.update(bleu4=bleu,key_grad=torch.stack(norms).mean().item())
        save(out/f'e{e}.json',dict(predictions=hyp,rows=rows))
        if not hist or va['nll']<min(r['valid']['nll'] for r in hist):
            save(work/'best.pt',net.state_dict())
        hist.append(dict(epoch=e,train=tr,valid=va,metrics=diag,lr=opt.param_groups[0]['lr']))
        save(last,dict(model=net.state_dict(),opt=opt.state_dict(),history=hist,rng=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state() if a.device.type=='cuda' else None))
        save(out/'history.json',hist)
        print(key,e,*(round(x,4) for x in (va['nll'],bleu,diag['entropy'],diag['boundary'],
                                          diag['zero_delta'],diag['key_grad'])),flush=True)
    save(out/'history.json',hist)
    save(out/'selected.json',dict(epoch=min(hist,key=lambda r:r['valid']['nll'])['epoch'],
                                  weights=digest((work/'best.pt').read_bytes())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--out',type=Path,default=ROOT/'work/advanced/luong')
    p.add_argument('--work',type=Path,default=ROOT/'work/luong')
    p.add_argument('--device',type=torch.device,default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args=p.parse_args()
    torch.set_num_threads(3)
    raw=dataset(args.data)
    vocab=tuple(Vocab(raw['train'][k]) for k in ('de','en'))
    data=[prepare(raw[k],vocab,args.device) for k in ('train','validation')]
    for seed in args.seeds:
        for name in ('luong_raw','luong_scaled'):
            train(name,seed,args,vocab,data,raw)
