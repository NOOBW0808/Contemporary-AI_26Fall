"""Prepare the exact frozen avg5 tensors locally for head ablation on a second device."""
from pathlib import Path
import argparse, torch
from evaluate import joint_model, read, digest, save, ROOT
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--joint',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    for seed in [42,43,44]:
        archive=read(ROOT/f'results/extension/validation/joint_avg5_{seed}/scores.json')['spec']
        net,meta=joint_model(a.joint,seed,'avg5','cpu',archive['validation'])
        assert meta['checkpoints']==archive['weights'][0]
        path=a.dest/f'avg{seed}.pt'
        save(path,net.state_dict())
        save(path.with_suffix('.json'),dict(seed=seed,files=meta['checkpoints'],validation=archive['validation'],
             digest=digest(path.read_bytes()),tokenizer=meta['config']['tokenizer']))
if __name__=='__main__':main()
