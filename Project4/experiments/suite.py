"""One entry point for offline audit, or regeneration of the controlled comparisons."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0,str(ROOT/"code/extension"))
from layout import REPEATS, Results


def invoke(script,*args):
    print(script,*args,flush=True)
    subprocess.run([sys.executable,"-B",script,*args],cwd=ROOT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["verify","train","summarize"])
    parser.add_argument("--data",type=Path,default=ROOT/"data/multi30k")
    parser.add_argument("--work",type=Path,default=ROOT/"work/controls")
    parser.add_argument("--out",type=Path,default=ROOT/"work/control_results")
    parser.add_argument("--device",choices=["cuda","cpu"])
    parser.add_argument("--workspace",type=Path,help="Unified workspace for verification or summaries")
    parser.add_argument("--standalone",action="store_true",help="Summarize only controls")
    a=parser.parse_args()
    if a.workspace and a.mode=="train":
        parser.error("Use main.py train for a unified workspace")
    paths = Results(a.workspace)
    scope = ["--work",str(paths.root)] if a.workspace else []
    if a.workspace:
        a.out = paths.controls
    data=["--data",str(a.data.resolve())]
    work=["--work",str(a.work.resolve())]
    dest=["--out",str(a.out.resolve())]
    device=["--device",a.device] if a.device else []
    ext="code/extension/"
    if a.mode=="verify":
        invoke("experiments/verify_models.py",*data)
        invoke("experiments/verify_results.py",*data,*scope)
        invoke(ext+"test_search.py")
        invoke(ext+"parity.py")
        invoke(ext+"audit.py",*data,*scope)
        invoke(ext+"audit_controls.py",*data,*scope)
        invoke("experiments/depth.py",*scope)
        invoke("experiments/budget.py",*data,*scope)
        return
    if a.mode=="train":
        repeats=["--seeds","43","44","--models",*REPEATS]
        for stage in ("fit","generate","semantic"):
            for group in ([],repeats):
                args=data+work+device+group
                if stage=="fit":
                    invoke(ext+"controls.py",*args)
                else:
                    invoke(ext+"score_controls.py",stage,*args,*dest)
    invoke(ext+"parity.py","--out",str(a.out.resolve()/"parity.json"))
    flags = ["--standalone"] if a.standalone or not a.workspace else []
    invoke(ext+"audit_controls.py",*data,*(scope or dest),"--export",*flags)
    invoke(ext+"plot_controls.py",*dest,*flags)


if __name__=="__main__":
    main()
