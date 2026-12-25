"""Remove each head before its output projection. Use the validation set only."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from sacrebleu.metrics import BLEU
from fit import ROOT, JointTransformer, PAD, batches, dataset, digest, encode, iterate, pairs_hash, read, save, tokenizer
from evaluate import translate, source_hash
from search import heads


def modules(net):
    for kind, blocks, field in [('encoder',net.encoder,'self_attn'),
                                ('decoder',net.decoder,'self_attn'),
                                ('cross',net.decoder,'cross_attn')]:
        for layer, block in enumerate(blocks,1):
            yield kind,layer,getattr(block,field)


def mask_head(attn, index):
    # This hook is shared by the full-sequence path and the incremental KV cache.
    def hook(module, inputs):
        x = inputs[0].clone()
        x[...,index*attn.width:(index+1)*attn.width] = 0
        return (x,)
    return attn.out.register_forward_pre_hook(hook)


@torch.inference_mode()
def measure(net, data, profile=False):
    totals, handles = {}, []
    def record(kind, layer):
        def inspect(attn, inputs):
            q, k, _, pad = inputs
            z = heads(attn.q(q),attn) @ heads(attn.k(k),attn).transpose(-1,-2) / attn.width**.5
            blocked = pad[:,None,None,:]
            if kind=='decoder':
                blocked = blocked | z.new_ones(z.shape[-2:],dtype=torch.bool).triu(1)
            p = z.masked_fill(blocked,-torch.inf).softmax(-1)
            n = (~blocked).sum(-1)
            entropy = -(p*p.clamp_min(1e-20).log()).sum(-1) / n.clamp_min(2).log()
            valid = (src.ne(PAD) if kind=='encoder' else tgt[:,1:].ne(PAD))[:,None,:]
            # A causal row with one legal key has zero entropy by convention.
            values = torch.stack([entropy,p.amax(-1),torch.ones_like(entropy)],-1)
            key = (kind,layer)
            totals[key] = totals.get(key,0) + (values*valid[...,None]).sum((0,2)).double()
        return inspect
    if profile:
        for kind,layer,a in modules(net):
            handles.append(a.register_forward_pre_hook(record(kind,layer)))
    loss, count = 0,0
    try:
        for src,tgt,n in iterate(data,64,None):
            logits = net(src,tgt[:,:-1])
            loss = loss + F.cross_entropy(logits.flatten(0,1),tgt[:,1:].flatten(),
                                          ignore_index=PAD,reduction='sum').double()
            count += n
    finally:
        for h in handles:
            h.remove()
    stats = {}
    for (kind,layer),values in totals.items():
        for i,(entropy,peak,size) in enumerate(values.tolist(),1):
            stats[f'{kind}_{layer}_{i}'] = dict(entropy=entropy/size,peak=peak/size,queries=int(size))
    return loss.item()/count, stats


def run(args, seed, split, tok):
    p = args.weights/f'avg{seed}.pt'
    meta = read(p.with_suffix('.json'))
    assert meta['seed']==seed and meta['validation']==pairs_hash(split)
    assert meta['digest']==digest(p.read_bytes()) and meta['tokenizer']==read(args.pieces/'tokenizer.json')
    net = JointTransformer()
    net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    net.to(args.device).eval()
    data = batches(split,tok,args.device)
    x = encode(tok,split['de'])
    refs = [s.lower() for s in split['en']]
    metric = BLEU(tokenize='13a')
    out = args.out/f's{seed}'
    config = dict(model=meta, source=digest(Path(__file__).read_bytes()), decode_source=source_hash(),
                  torch=str(torch.__version__),device=str(args.device),validation=pairs_hash(split))
    if (out/'config.json').exists():
        assert read(out/'config.json')==config
    save(out/'config.json',config)

    def evaluate(key,profile=False):
        nll,stats = measure(net,data,profile)
        hyp = translate([net],x,tok.decode,['greedy'])[0]['greedy']
        score = metric.corpus_score([s.lower() for s in hyp],[refs]).score
        res = dict(nll=nll,bleu4=score,predictions=hyp)
        if profile:
            res['profile']=stats
        print(seed,key,round(nll,5),round(score,4),flush=True)
        return res

    base = evaluate('baseline',True)
    save(out/'baseline.json',base)
    for kind,layer,a in modules(net):
        for i in range(a.heads):
            key = f'{kind}_{layer}_{i+1}'
            path = out/(key+'.json')
            if path.exists():
                continue
            handle = mask_head(a,i)
            try:
                result = evaluate(key)
            finally:
                handle.remove()
            save(path,result)
    restored = evaluate('restored')
    assert all(restored[k]==base[k] for k in restored)
    save(out/'restored.json',dict(nll=restored['nll'],bleu4=restored['bleu4'],identical=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--weights',type=Path,default=ROOT/'staging')
    p.add_argument('--pieces',type=Path,default=ROOT/'work/controls/pieces')
    p.add_argument('--out',type=Path,default=ROOT/'work/advanced/heads')
    p.add_argument('--device',type=torch.device,default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args=p.parse_args()
    torch.set_num_threads(3)
    raw=dataset(args.data)
    tok=tokenizer(raw['train'],args.pieces)
    for seed in args.seeds:
        run(args,seed,raw['validation'],tok)
