"""Validate all policies before freezing one common decision for the three seeds."""
import argparse
from pathlib import Path
import time
import torch
from torch.nn.utils.rnn import pad_sequence
from fit import ROOT, EOS, dataset, digest, pairs_hash, tokenizer, encode, read, save, batches, iterate
from evaluate import (BATCH, LIMIT, WIDTH, POLICIES, SEEDS, translate, lexical, choose,
                      store_predictions, source_hash, semantic)
from search import search, tokenize
from feeding import FeedingGRU
from data import metrics

SPECIAL = 'lp1.6_rep0.5'
MODES = ('best','avg5')


def weights(work,seed,mode,device):
    folder=work/f's{seed}'
    cfg=read(folder/'config.json')
    history=read(folder/'history.json')
    chosen=read(folder/'selection.json')
    assert cfg['seed']==seed and len(history)==cfg['epochs']==40 and mode in MODES
    assert cfg['tokenizer']==read(work/'tokenizer.json')
    assert [c['epoch'] for c in chosen]==[r['epoch'] for r in sorted(history,key=lambda r:r['valid']['nll'])[:5]]
    for i,rec in enumerate(chosen[:1 if mode=='best' else 5]):
        p=folder/f"epoch{rec['epoch']}.pt"
        assert digest(p.read_bytes())==rec['sha256']
        ck=torch.load(p,map_location='cpu',weights_only=True)
        if i==0:
            avg={k:v.clone() for k,v in ck.items()}
        else:
            for k,v in ck.items():
                avg[k].lerp_(v,1/(i+1))
    net=FeedingGRU()
    net.load_state_dict(avg)
    return net.to(device).eval(),dict(config=cfg,history=history,chosen=chosen)


def penalty(text):
    t=tokenize(text.lower()).split()
    tri=list(zip(t,t[1:],t[2:]))
    return .5*(len(tri)-len(set(tri)))


def predict(net,x,tok,policies):
    if policies!=[SPECIAL]:
        return translate([net],x,tok.decode,policies)[0]
    order=sorted(range(len(x)),key=lambda i:len(x[i]))
    pred=[None]*len(x)
    for i in range(0,len(order),BATCH):
        idx=order[i:i+BATCH]
        src=pad_sequence([x[j] for j in idx],batch_first=True).to(next(net.parameters()).device)
        beam=search([net],src,WIDTH,LIMIT,alpha=1.4)
        for j,(ids,scores,lens) in zip(idx,zip(*(a.tolist() for a in beam)),strict=True):
            texts=[tok.decode(s[:n-1] if s[n-1]==EOS else s[:n]) for s,n in zip(ids,lens)]
            rank=[sc/((5+n)/6)**1.6-penalty(t) for sc,n,t in zip(scores,lens,texts)]
            pred[j]=texts[max(range(len(rank)),key=rank.__getitem__)]
    return {SPECIAL:pred}


@torch.inference_mode()
def intervention(net,data):
    def nll(feed):
        loss,n=0,0
        for src,tgt,size in iterate(data,BATCH,None):
            logits=net(src,tgt[:,:-1],feed=feed)
            loss=loss+torch.nn.functional.cross_entropy(logits.flatten(0,1),tgt[:,1:].flatten(),
                                                        ignore_index=0,reduction='sum').double()
            n+=size
        return loss.item()/n
    return dict(normal=nll(True),zero_feed=nll(False))


def validate(a,raw,tok):
    valid=raw['validation']
    x=encode(tok,valid['de'])
    data=batches(valid,tok,a.device)
    entries=[]
    for seed in a.seeds:
        for mode in MODES:
            net,meta=weights(a.work,seed,mode,a.device)
            cfg=meta['config']
            assert cfg['validation']==pairs_hash(valid) and cfg['training']==pairs_hash(raw['train'])
            save(a.out/'training'/f's{seed}.json',meta)
            folder=a.out/'validation'/f'{mode}_{seed}'
            spec=dict(mode=mode,seed=seed,chosen=meta['chosen'],source=source_hash(),
                      script=digest(Path(__file__).read_bytes()),validation=cfg['validation'])
            if (folder/'scores.json').exists():
                result=read(folder/'scores.json')
                assert result['spec']==spec
            else:
                scores={}
                for methods in (['greedy'],list(POLICIES),[SPECIAL]):
                    for key,texts in predict(net,x,tok,methods).items():
                        store_predictions(folder/(key+'.json'),valid,texts)
                        scores[key]=lexical(texts,valid['en'])
                        print(seed,mode,key,round(scores[key]['BLEU-4'],4),flush=True)
                result=dict(spec=spec,scores=scores,intervention=intervention(net,data))
                save(folder/'scores.json',result)
            entries.append(result)
    if tuple(a.seeds)==SEEDS:
        frozen=dict(winner=choose(entries),training=pairs_hash(raw['train']),validation=pairs_hash(valid),
                    source=source_hash(),script=digest(Path(__file__).read_bytes()),beam=WIDTH,limit=LIMIT,batch=BATCH)
        path=a.out/'selection.json'
        if path.exists():
            assert read(path)==frozen
        save(path,frozen)
        print(frozen,flush=True)


def test(a,raw,tok):
    path=a.out/'selection.json'
    frozen=read(path)
    assert frozen['source']==source_hash() and frozen['script']==digest(Path(__file__).read_bytes())
    assert frozen['validation']==pairs_hash(raw['validation']) and frozen['training']==pairs_hash(raw['train'])
    win=frozen['winner']
    split=raw['test']
    x=encode(tok,split['de'])
    results={}
    for seed in SEEDS:
        for name,mode,policy in [('selected',win['mode'],win['policy']),('greedy','avg5','greedy')]:
            key=f'{name}_{seed}'
            net,meta=weights(a.work,seed,mode,a.device)
            assert read(a.out/'training'/f's{seed}.json')==meta
            start=time.perf_counter()
            texts=predict(net,x,tok,[policy])[policy]
            elapsed=time.perf_counter()-start
            store_predictions(a.out/'test'/f'{key}.json',split,texts)
            results[key]=dict(mode=mode,policy=policy,seconds=elapsed,scores=lexical(texts,split['en']),
                              original_protocol=metrics(texts,split['en']),parameters=meta['config']['parameters'])
            print(key,round(results[key]['scores']['BLEU-4'],4),flush=True)
    save(a.out/'lexical.json',dict(selection=digest(path.read_bytes()),systems=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['validate','test','semantic'])
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--work',type=Path,default=ROOT/'work/feeding')
    p.add_argument('--out',type=Path,default=ROOT/'work/advanced/feeding')
    p.add_argument('--device',type=torch.device,default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    a=p.parse_args()
    torch.set_num_threads(3)
    raw=dataset(a.data)
    if a.stage=='semantic':
        semantic(a,raw)
    else:
        (validate if a.stage=='validate' else test)(a,raw,tokenizer(raw['train'],a.work))
