"""Multi30k entry point. Fresh outputs are isolated from the three archived experiment batches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"code/extension"))
from layout import REPEATS, Results

EXT = "code/extension/"
GROUPS = ("baseline","extension","controls")


def plan(action, group, data, work, device):
    dataset = ["--data",str(data)]
    dev = ["--device",device] if device else []
    paths = Results(work)
    scope = ["--work",str(work)] if work else []
    base, out = paths.base, paths.extension
    if action=="prepare":
        yield ["experiments/download_dataset.py",*dataset]
    elif action=="verify":
        yield ["experiments/suite.py","verify",*dataset,*(["--workspace",str(work)] if work else [])]
    elif action=="analyze":
        yield ["experiments/depth.py","--export",*scope]
        yield ["experiments/budget.py","--export",*dataset,*scope]
    elif action=="audit" or group=="archive" and action=="evaluate":
        for script in ("experiments/verify_results.py", EXT+"audit.py", EXT+"audit_controls.py"):
            yield [script,*dataset,*scope]
    else:
        joint = work/"joint"
        for g in GROUPS if group=="all" else (group,):
            if g=="baseline":
                if action=="train":
                    yield ["experiments/resumable.py","--suite","--output",str(base),*dataset,*dev]
                else:
                    # Training already evaluates all selected checkpoints and saves their predictions.
                    yield ["experiments/verify_results.py",*dataset,*scope]
            elif g=="extension":
                if action=="train":
                    yield [EXT+"fit.py","--work",str(joint),*dataset,*dev]
                else:
                    options = [*dataset,"--base",str(base),"--work",str(joint),"--out",str(out)]
                    yield [EXT+"diagnose.py",*options]
                    for stage in ("word","joint","freeze","test","semantic"):
                        yield [EXT+"evaluate.py",stage,*options,*dev]
                    yield [EXT+"audit.py","--export",*scope,*dataset]
            elif g=="controls":
                dest = ["--out",str(paths.controls)]
                for stage in (["fit"] if action=="train" else ["generate","semantic"]):
                    for args in ([],["--seeds","43","44","--models",*REPEATS]):
                        job = ["controls.py"] if stage=="fit" else ["score_controls.py",stage,*dest]
                        yield [EXT+job[0],*job[1:],*dataset,*dev,"--work",str(work/"controls"),*args]
                if action=="evaluate":
                    yield ["experiments/suite.py","summarize",*dataset,"--workspace",str(work),
                           *(["--standalone"] if group=="controls" else [])]


def fingerprint(data):
    files = [Path(__file__),ROOT/"experiments/resumable.py",*sorted((ROOT/"code").rglob("*.py"))]
    arrow = sorted(data.rglob("*.arrow"))
    if not arrow:
        raise FileNotFoundError(f"No dataset at {data}. Run prepare first.")
    return {str(p.relative_to(ROOT) if p in files else p.relative_to(data)):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in files+arrow}


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(tmp,path)


def run_job(job, work, frozen):
    print(subprocess.list2cmdline([sys.executable,"-B",*job]),flush=True)
    command = [sys.executable,"-B",*job]
    if frozen:
        subprocess.run(command,cwd=ROOT,check=True)
        return
    marker = work/"progress.json"
    status = dict(job=job,state="running",started=time.time())
    atomic(marker,status)
    tail = []
    try:
        with subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env={**os.environ,"PYTHONIOENCODING":"utf-8"},text=True,
                              encoding="utf-8",errors="replace") as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                tail = (tail+[line.rstrip()])[-16:]
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,command)
    except BaseException as exc:
        status.update(state="failed",reason=str(exc),tail=tail,
                      oom="out of memory" in " ".join(tail).lower(),
                      resume="Repeat the same command. Incomplete epochs restart at the last saved boundary.")
        atomic(marker,status)
        raise
    atomic(marker,dict(status,state="complete",ended=time.time()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","train","evaluate","audit","analyze","verify","translate"))
    p.add_argument("--text",help="German input for translate")
    p.add_argument("--model",help="Translation model, defaults to transformer")
    p.add_argument("--seed",type=int,choices=(42,43,44))
    p.add_argument("--group",choices=("all","archive",*GROUPS))
    p.add_argument("--data",type=Path,default=ROOT/"data/multi30k")
    p.add_argument("--work",type=Path,help="Training workspace. Omit for archive analysis and verification.")
    p.add_argument("--device",choices=("cpu","cuda"))
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.group and a.action not in ("train","evaluate"):
        p.error("--group applies to train and evaluate only")
    group = a.group or ("archive" if a.action=="evaluate" and not a.work else "all")
    if group=="archive" and (a.action=="train" or a.work):
        p.error("Archive evaluation requires no --work")
    if a.action=="prepare" and a.work:
        p.error("Use --data to select the dataset directory")
    data = a.data.resolve()
    work = a.work.resolve() if a.work else None
    if a.action in ("train","translate") or (a.action=="evaluate" and group!="archive"):
        work = work or ROOT/"work/unified"
    if work and (work.is_relative_to(ROOT/"results") or work.is_relative_to(data) or work==ROOT):
        p.error("Choose a separate work directory")
    if a.action=="translate":
        if not a.text or not a.text.strip():
            p.error("translate requires --text")
        job = [EXT+"infer.py","--work",str(work),"--model",a.model or "transformer",
               "--seed",str(a.seed or 42),"--device",a.device or "cpu","--text="+a.text]
        if a.dry_run:
            print(subprocess.list2cmdline(job))
        else:
            run_job(job,work,True)
        return
    if any(x is not None for x in (a.text,a.model,a.seed)):
        p.error("--text, --model and --seed apply to translate only")
    frozen = a.action not in ("train","evaluate") or group=="archive"
    if work and not a.dry_run and a.action!="train":
        paths = Results(work)
        required = []
        if a.action in ("audit","verify","analyze"):
            required = [paths.base/"selected_runs.json",paths.extension/"test.json",paths.controls/"systems.csv"]
            if a.action in ("analyze","verify"):
                required.extend([paths.extension/"paired.json",paths.controls/"cases.json"])
        elif a.action=="evaluate":
            if group!="controls":
                required.append(paths.base/"selected_runs.json")
            if group in ("all","extension"):
                required.append(work/"joint/joint.model")
            if group in ("all","controls"):
                required.append(work/"controls/pieces/joint.model")
        for path in required:
            if not path.is_file():
                p.error(f"Missing {path}. Check --work and complete the required groups first.")
    if work:
        print("Workspace:",work,flush=True)
    if not frozen:
        if not a.dry_run:
            identity = fingerprint(data)
            path = work/"sources.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=identity:
                p.error("Code or data changed. Choose a fresh --work.")
            if not path.exists() and work.exists() and any(work.iterdir()):
                p.error("Use an empty --work or a previous unified run")
            work.mkdir(parents=True,exist_ok=True)
            atomic(path,identity)
    for job in plan(a.action, group, data, work, a.device):
        cacheable = not frozen and a.action=="evaluate" and job[0] in (EXT+"evaluate.py",EXT+"score_controls.py",EXT+"diagnose.py")
        if cacheable and not a.dry_run:
            done = work/("done-"+hashlib.sha256(json.dumps(job).encode()).hexdigest()+".json")
            if done.exists() and json.loads(done.read_text(encoding="utf-8"))==job:
                print("Completed",job[0],job[1])
                continue
        if a.dry_run:
            print(subprocess.list2cmdline(job))
        else:
            run_job(job,work,frozen)
            if cacheable:
                atomic(done,job)


if __name__=="__main__":
    main()
