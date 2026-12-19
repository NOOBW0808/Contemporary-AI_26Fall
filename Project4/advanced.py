"""Run or audit the additional experiments against the archived Project4 results."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
EXT=ROOT/'code/extension'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['verify','controls','feeding','heads','luong','all','export','plot'])
    p.add_argument('--data',type=Path,default=ROOT/'data/multi30k')
    p.add_argument('--work',type=Path,help='Run directory. Omit for verification of the published archive.')
    p.add_argument('--joint',type=Path,help='Archive-matched joint Transformer work directory with all 15 checkpoints')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--check-weights',type=Path,help='Check the downloaded weights during verification')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    w=(a.work or ROOT/'work').resolve()
    if w.is_relative_to(ROOT/'results') or w.is_relative_to(a.data.resolve()) or w==ROOT:
        p.error('Choose an independent work directory.')
    out=ROOT/'results/advanced' if not a.work and a.stage in ('verify','plot') else w/'advanced'
    def run(script,*args):
        job=[sys.executable,'-B',str(EXT/(script+'.py')),*map(str,args)]
        print(subprocess.list2cmdline(job),flush=True)
        if not a.dry_run:
            subprocess.run(job,check=True)
    data=['--data',a.data.resolve()]
    device=['--device',a.device]
    stage=a.stage
    if stage in ('all','heads') and not a.joint and not (w/'staging/avg42.pt').exists():
        p.error('Use --joint for the original Transformer checkpoints or supply the prepared tensors in WORK/staging.')
    if stage in ('all','controls'):
        args=[*data,*device,'--work',w/'controls','--models','lstm','post','bpe','word',
              'unshared','unsmoothed','large','--seeds',43,44]
        run('controls',*args)
        for step in ('generate','semantic'):
            run('score_controls',step,*args,'--out',out/'controls')
    if stage in ('all','feeding'):
        args=[*data,*device,'--work',w/'feeding']
        run('train_feeding',*args)
        for step in ('validate','test','semantic'):
            run('score_feeding',step,*args,'--out',out/'feeding')
    if stage in ('all','heads'):
        if a.joint:
            run('prepare_heads','--joint',a.joint,'--dest',w/'staging')
        args=[*data,*device,'--weights',w/'staging','--pieces',w/'controls/pieces']
        run('head_ablation',*args,'--out',out/'heads')
        for step in ('generate','semantic'):
            run('matched_greedy',step,*args,'--out',out/'matched')
    if stage in ('all','luong'):
        run('luong_dynamics',*data,*device,'--work',w/'luong','--out',out/'luong')
    if stage in ('all','verify','export'):
        run('test_advanced')
        run('audit_advanced',*data,'--out',out,*(['--export'] if stage!='verify' else []),
            *(['--weights',a.check_weights] if a.check_weights else []))
    if stage in ('all','export','plot'):
        run('plot_advanced','--out',out)


if __name__=='__main__':
    main()
