"""Recompute the supplementary tables from the predictions, with optional checkpoint checks."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict
import torch
from sacrebleu.metrics import BLEU
from fit import ROOT, dataset, digest, pairs_hash, read, save
from layout import REPEATS, METRICS
from controls import PLAN, source
from audit_controls import recompute, check_table
from audit import aligned, check_values, paired
from evaluate import SEEDS, POLICIES, lexical, choose, source_hash
from data import metrics
from feeding import FeedingGRU
from score_feeding import MODES, SPECIAL
from cloud_pairs import Split

ARCHIVE = ROOT/'results'
CODE = Path(__file__).parent
COMPARISONS = [('luong_scaled','luong_raw'),('lstm','gru'),('pre','gru'),('pre','post'),
               ('bpe','word'),('bpe','unshared'),('bpe','unsmoothed'),('large','bpe'),
               ('feed_selected','feed_greedy'),('feed_greedy','joint_greedy'),
               ('feed_selected','joint_selected'),('feed_selected','word_attention')]


def fingerprint(*names):
    return digest(b''.join((CODE/(s+'.py')).read_bytes() for s in names))


def weight(path, expected):
    assert len(bytes.fromhex(expected))==32
    if path:
        assert digest(path.read_bytes())==expected,path


def ablations(a,raw,hashes,rows,hyps):
    for model in PLAN:
        for seed in SEEDS:
            repeat=seed==42 or model in REPEATS
            key=f'{model}_{seed}'
            folder=(ARCHIVE if repeat else a.out)/'controls'/key
            record,detail,hyp=recompute(folder,raw,hashes,model,seed,source())
            meta=read(folder/'lock.json')
            if a.weights and not repeat:
                weight(a.weights/'controls'/key/'best.pt',meta['selected']['weights'])
            rows.append(dict(name=model,seed=seed,parameters=record['parameters'],
                             decoder='best_greedy',device=meta['config']['device'],
                             **{k:record[k] for k in METRICS}))
            hyps[model].append(hyp)
    print('33 control runs checked',flush=True)


def feeding(a,raw,hashes):
    out=a.out/'feeding'
    entries,table=[],[]
    params=sum(p.numel() for p in FeedingGRU().parameters())
    valid=pairs_hash(raw['validation'])
    train=pairs_hash(raw['train'])
    for seed in SEEDS:
        meta=read(out/'training'/f's{seed}.json')
        cfg=meta['config']
        assert cfg['seed']==seed and cfg['training']==cfg['tokenizer']['train']==train
        assert cfg['validation']==valid and cfg['parameters']==params==6303728
        assert cfg['source']==fingerprint('feeding','train_feeding','fit')
        assert (cfg['batch'],cfg['peak'],cfg['warmup'],cfg['smoothing'])==(160,.0015,800,.1)
        log=meta['history']
        assert [x['epoch'] for x in log]==list(range(1,41))
        assert [x['epoch'] for x in meta['chosen']]==[x['epoch'] for x in sorted(log,key=lambda r:r['valid']['nll'])[:5]]
        assert all(math.isfinite(x[k]['nll']) for x in log for k in ('train','valid'))
        if a.weights:
            base=a.weights/'feeding'
            weight(base/'joint.model',cfg['tokenizer']['model'])
            for item in meta['chosen']:
                weight(base/f's{seed}'/f"epoch{item['epoch']}.pt",item['sha256'])
        for mode in MODES:
            path=out/'validation'/f'{mode}_{seed}'
            r=read(path/'scores.json')
            assert r['spec']==dict(seed=seed,mode=mode,chosen=meta['chosen'],source=source_hash(),
                                   script=fingerprint('score_feeding'),validation=valid)
            assert set(r['scores'])=={'greedy',*POLICIES,SPECIAL}
            entries.append(r)
            for policy,stats in r['scores'].items():
                hyp=aligned(path/f'{policy}.json',hashes['validation'])
                check_values(stats,lexical(hyp,raw['validation']['en']))
                table.append(dict(seed=seed,mode=mode,policy=policy,**stats))
    frozen=read(out/'selection.json')
    assert frozen['source']==source_hash() and frozen['script']==fingerprint('score_feeding')
    assert frozen['training']==train and frozen['validation']==valid
    check_values(frozen['winner'],choose(entries))
    check_table(a.out/'validation.csv',table,a.export)
    print('36 validation sets checked',frozen['winner'],flush=True)
    return frozen['winner']


def comparisons(a,raw,hashes,rows,hyps,winner):
    for folder,prefixes in [('feeding',['selected','greedy']),('matched',['joint']),('extension',['joint','rnn_attention'])]:
        out=(ARCHIVE if folder=='extension' else a.out)/folder
        result=read(out/'test.json')
        assert result['samples']==1000 and result['test']==pairs_hash(raw['test'])
        assert result['selection']==digest((out/'selection.json').read_bytes())
        assert 'microsoft/deberta-large-mnli_L18_no-idf' in result['bert_signature']
        for prefix in prefixes:
            for seed in SEEDS:
                key=f'{prefix}_{seed}'
                row=result['systems'][key]
                if folder=='feeding':
                    name='feed_'+prefix
                    spec=winner if prefix=='selected' else dict(mode='avg5',policy='greedy')
                    assert (row['mode'],row['policy'])==(spec['mode'],spec['policy'])
                elif folder=='matched':
                    name='joint_greedy'
                    spec=read(out/'selection.json')
                    assert spec['models'][str(seed)]==read(a.out/f'heads/s{seed}/config.json')['model']
                    assert spec['source']==source_hash() and (spec['mode'],spec['policy'])==('avg5','greedy')
                else:
                    name='joint_selected' if prefix=='joint' else 'word_attention'
                    spec=read(out/'selection.json')['systems'][key]
                hyp=aligned(out/'test'/f'{key}.json',hashes['test'])
                check_values(row['original_protocol'],metrics(hyp,raw['test']['en']))
                scores=lexical(hyp,raw['test']['en'])
                f1=read(out/'bert'/f'{key}.json')
                assert len(f1)==1000 and abs(mean(f1)-row['scores']['BERTScore-F1'])<1e-6
                scores['BERTScore-F1']=row['scores']['BERTScore-F1']
                check_values(row['scores'],scores)
                rows.append(dict(name=name,seed=seed,parameters=row['parameters'],
                                 decoder=spec['mode']+'_'+spec['policy'],
                                 device='archive' if folder=='extension' else 'RTX A4000',
                                 **{k:scores[k] for k in METRICS}))
                hyps[name].append(hyp)


def check_bleu(result,refs):
    texts=result['predictions']
    assert len(texts)==len(refs)==1014
    return BLEU(tokenize='13a').corpus_score([s.lower() for s in texts],[refs]).score


def head_study(a,raw,refs):
    table=[]
    for seed in SEEDS:
        path=a.out/'heads'/f's{seed}'
        cfg=read(path/'config.json')
        assert cfg['source']==fingerprint('head_ablation') and cfg['decode_source']==source_hash()
        assert cfg['validation']==pairs_hash(raw['validation'])==cfg['model']['validation']
        old=ARCHIVE/f'extension/validation/joint_avg5_{seed}'
        assert cfg['model']['files']==read(old/'scores.json')['spec']['weights'][0]
        base=read(path/'baseline.json')
        check_values(base['bleu4'],check_bleu(base,refs))
        restored=read(path/'restored.json')
        assert restored==dict(bleu4=base['bleu4'],nll=base['nll'],identical=True)
        assert len(base['profile'])==36
        old_text=[r['prediction'] for r in read(old/'greedy.json')]
        print('Baseline',seed,base['bleu4'],'archive disagreements',sum(x!=y for x,y in zip(old_text,base['predictions'],strict=True)))
        for kind in ('encoder','decoder','cross'):
            for layer in (1,2,3):
                for i in (1,2,3,4):
                    key=f'{kind}_{layer}_{i}'
                    result=read(path/f'{key}.json')
                    check_values(result['bleu4'],check_bleu(result,refs))
                    changed=sum(x!=y for x,y in zip(base['predictions'],result['predictions'],strict=True))
                    table.append(dict(seed=seed,kind=kind,layer=layer,head=i,**base['profile'][key],
                              baseline=base['bleu4'],masked=result['bleu4'],drop=base['bleu4']-result['bleu4'],
                              nll=base['nll'],masked_nll=result['nll'],delta_nll=result['nll']-base['nll'],
                              changed=changed))
    check_table(a.out/'heads.csv',table,a.export)
    print('108 head interventions checked',flush=True)

def dynamics(a,raw,refs):
    rows=[]
    for seed in SEEDS:
        init=set()
        for name in ('luong_raw','luong_scaled'):
            key=f'{name}_{seed}'
            path=a.out/'luong'/key
            cfg=read(path/'config.json')
            assert cfg['source']==source() and cfg['script']==fingerprint('luong_dynamics')
            assert cfg['name']==name and cfg['seed']==seed
            assert cfg['training']==pairs_hash(raw['train']) and cfg['validation']==pairs_hash(raw['validation'])
            init.add(cfg['init'])
            hist=read(path/'history.json')
            assert [r['epoch'] for r in hist]==list(range(1,21))
            best=read(path/'selected.json')
            assert best['epoch']==min(hist,key=lambda r:r['valid']['nll'])['epoch']
            weight(a.weights/'luong'/key/'best.pt' if a.weights else None,best['weights'])
            for row in hist:
                e=row['epoch']
                saved=read(path/f'e{e}.json')
                m=row['metrics']
                check_values(m['bleu4'],check_bleu(saved,refs))
                assert len(saved['rows'])==1014
                totals=[sum(col) for col in zip(*saved['rows'],strict=True)]
                assert totals[0]==m['positions']==13146
                names=('raw_variance','variance','entropy','bos','eos','peak','word_nll','zero_delta')
                for k,v in zip(names,totals[1:],strict=True):
                    check_values(m[k],v/totals[0])
                assert math.isclose(m['variance']*(224 if name=='luong_scaled' else 1),m['raw_variance'],rel_tol=1e-6)
                assert 0<=m['boundary']<=1 and 0<=m['entropy']<=1 and 0<=m['key_grad']<math.inf
                check_values(m['boundary'],m['bos']+m['eos'])
                rows.append(dict(name=name,seed=seed,epoch=e,best=int(e==best['epoch']),
                                 train_nll=row['train']['nll'],valid_nll=row['valid']['nll'],
                                 grad=row['train']['grad_norm'],lr=row['lr'],**m))
        assert len(init)==1
    check_table(a.out/'luong.csv',rows,a.export)
    print('6 Luong runs and 120 epoch records checked',flush=True)


def audit(a):
    torch.set_num_threads(3)
    manifest=a.out/'cloud_manifest.json'
    if a.part=='all' and manifest.exists():
        cloud=read(manifest)
        assert len(cloud['results'])==395 and len(cloud['weights'])==48
        for path,sha in cloud['results'].items():
            weight(a.out/path,sha)
        if a.weights:
            for path,sha in cloud['weights'].items():
                weight(a.weights/path,sha)
        print('Cloud manifest checked',flush=True)
    raw={k:Split({c:list(v[c]) for c in ('de','en')}) for k,v in dataset(a.data).items()}
    hashes={k:[digest((s+'\0'+t).encode()) for s,t in zip(raw[k]['de'],raw[k]['en'])]
            for k in ('validation','test')}
    refs=[s.lower() for s in raw['validation']['en']]
    rows,hyps=[],defaultdict(list)
    if a.part in ('all','controls'):
        ablations(a,raw,hashes,rows,hyps)
    if a.part in ('all','heads'):
        head_study(a,raw,refs)
    if a.part in ('all','luong'):
        dynamics(a,raw,refs)
    if a.part in ('all','feeding'):
        winner=feeding(a,raw,hashes)
        comparisons(a,raw,hashes,rows,hyps,winner)
    if a.part=='all':
        assert len(rows)==48 and len(hyps)==16
        check_table(a.out/'systems.csv',rows,a.export)
        averages=[]
        for name in hyps:
            sub=[r for r in rows if r['name']==name]
            assert [r['seed'] for r in sub]==list(SEEDS)
            averages.append(dict(name=name,parameters=sub[0]['parameters'],decoder=sub[0]['decoder'],
                                 n=3,**{k:mean(r[k] for r in sub) for k in METRICS},
                                 sd_bleu4=stdev(r['BLEU-4'] for r in sub)))
        check_table(a.out/'averages.csv',averages,a.export)
        diffs=paired(hyps,raw['test']['en'],COMPARISONS)
        for (x,y),d in zip(COMPARISONS,diffs['comparisons'].values(),strict=True):
            def values(name):
                return [r['BLEU-4'] for r in rows if r['name']==name]
            d['by_seed']=[u-v for u,v in zip(values(x),values(y),strict=True)]
            assert abs(mean(d['by_seed'])-d['delta'])<1e-8
        if a.export:
            save(a.out/'paired.json',diffs)
        check_values(read(a.out/'paired.json'),diffs)
        print('OK: 48 test sets, 12 paired comparisons, 3 seeds. F1 checked from saved values.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--out',type=Path,default=ARCHIVE/'advanced')
    p.add_argument('--part',choices=['all','controls','heads','luong','feeding'],default='all')
    p.add_argument('--weights',type=Path,help='Optional downloaded checkpoints directory')
    p.add_argument('--export',action='store_true')
    audit(p.parse_args())
