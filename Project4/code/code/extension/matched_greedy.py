"""Evaluate the frozen, unmasked Transformer with exactly the BiGRU greedy protocol."""
import argparse
from pathlib import Path
import torch
from fit import ROOT, JointTransformer, dataset, digest, pairs_hash, read, save, tokenizer, encode
from evaluate import translate, lexical, store_predictions, semantic, SEEDS, BATCH, LIMIT, source_hash
from data import metrics


def generate(a,raw):
    tok=tokenizer(raw['train'],a.pieces)
    systems={}
    split=raw['test']
    x=encode(tok,split['de'])
    models={str(s):read(a.weights/f'avg{s}.json') for s in SEEDS}
    frozen=dict(policy='greedy',mode='avg5',source=source_hash(),models=models,batch=BATCH,limit=LIMIT)
    path=a.out/'selection.json'
    if path.exists():
        assert read(path)==frozen
    save(path,frozen)
    for seed in SEEDS:
        w=a.weights/f'avg{seed}.pt'
        meta=models[str(seed)]
        assert digest(w.read_bytes())==meta['digest'] and meta['validation']==pairs_hash(raw['validation'])
        assert meta['tokenizer']==read(a.pieces/'tokenizer.json')
        net=JointTransformer()
        net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
        net.to(a.device).eval()
        outputs,seconds=translate([net],x,tok.decode,['greedy'])
        hyp=outputs['greedy']
        key=f'joint_{seed}'
        store_predictions(a.out/'test'/f'{key}.json',split,hyp)
        systems[key]=dict(parameters=sum(p.numel() for p in net.parameters()),seconds=seconds,
                          scores=lexical(hyp,split['en']),original_protocol=metrics(hyp,split['en']))
        print(key,systems[key]['scores'],flush=True)
    save(a.out/'lexical.json',dict(selection=digest(path.read_bytes()),systems=systems))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['generate','semantic'])
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--weights',type=Path,default=ROOT/'staging')
    p.add_argument('--pieces',type=Path,default=ROOT/'work/controls/pieces')
    p.add_argument('--out',type=Path,default=ROOT/'work/advanced/matched')
    p.add_argument('--device',type=torch.device,default='cuda')
    a=p.parse_args()
    torch.set_num_threads(3)
    (generate if a.stage=='generate' else semantic)(a,dataset(a.data))
