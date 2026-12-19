"""校验正式报告和实验记录，在独立副本中运行测试，打包后逐项回读。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", "__pycache__", ".pytest_cache", "results_reproduced", ".venv"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_sources():
    manifest = json.loads((ROOT/"results/research/summary.json").read_text(encoding="utf8"))["source_records"]
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT/"results"/name).read_bytes()).hexdigest() != digest:
            raise ValueError(("original record changed", name))
    counts = {}
    for name, expected in (("heldout_raw", 2772), ("ablation_raw", 1320),
                           ("paths_raw", 1056), ("value_grid", 20736), ("t3_sweep", 42)):
        counts[name] = len(table(ROOT/"results/followup"/(name+".csv")))
        if counts[name] != expected:
            raise ValueError(("record count differs", name, counts[name], expected))
    if len(table(ROOT/"results/research/ordering_factorial.csv")) != 12:
        raise ValueError("missing factorial configuration")
    for path in (ROOT/"README.md", ROOT/"experiments/APPENDIX.md", ROOT/"report/report.md"):
        text = path.read_text(encoding="utf8")
        for ref in re.findall(r"\]\(([^)]+)\)", text):
            if not ref.startswith(("http:", "https:", "#")):
                target = path.parent/unquote(ref)
                if not target.exists():
                    raise ValueError(("broken link", path, ref))
    return counts


def package(output):
    records = verify_sources()
    build = json.loads((ROOT/"report/build_check.json").read_text(encoding="utf8"))
    required = {"report.md", "report.html", "report.pdf", "style.css", "build.py"}
    required.update(p.relative_to(ROOT/"report").as_posix() for p in (ROOT/"report/figures").glob("*.svg"))
    if set(build["sha256"]) != required:
        raise ValueError("报告文件清单已变化，请先执行 python report/build.py")
    for name, digest in build["sha256"].items():
        if hashlib.sha256((ROOT/"report"/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 已变化，请先执行 python report/build.py")
    files = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and not set(p.relative_to(ROOT).parts).intersection(SKIP)
                   and p.resolve() != output.resolve())
    # 先在副本中重建主要结果，避免生成流程意外更改随附计时。
    with tempfile.TemporaryDirectory(prefix="ai-lab-check-") as scratch:
        folder = Path(scratch)/"submission"
        for p in files:
            dest = folder/p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
        run = subprocess.run([sys.executable, "-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-v"],
                             cwd=folder, capture_output=True, encoding="utf8", check=True)
        if "Ran 21 tests" not in run.stderr or not run.stderr.rstrip().endswith("OK"):
            raise ValueError(run.stderr)
        rebuilt = subprocess.run([sys.executable, "-X", "utf8", "-m", "experiments.research", "build"],
                                 cwd=folder, capture_output=True, encoding="utf8", check=True)
        for name in ("heldout.csv", "t3_sweep.csv", "heldout_comparison.csv", "cache_ablation.csv",
                     "tie_break.csv", "ordering_factorial.csv", "ordering_traces.json",
                     "heldout.svg", "ablation.svg", "sweep.svg", "summary.json"):
            if (folder/"results_reproduced/research"/name).read_bytes() != (folder/"results/research"/name).read_bytes():
                raise ValueError(("rebuild differs", name))
        cache_records = folder/"results/research/cache_move_order_raw.csv"
        cache_output = folder/"results_reproduced/cache_move_order"
        subprocess.run([sys.executable, "-X", "utf8", "-m", "experiments.cache_move_order",
                        "--from-raw", str(cache_records), "--output", str(cache_output)],
                       cwd=folder, check=True)
        if (cache_output/"cache_move_order.csv").read_bytes() != (
                folder/"results/research/cache_move_order.csv").read_bytes():
            raise ValueError("cache move order summary differs")
        print(run.stderr.strip())
        print(rebuilt.stdout.strip())
    report = dict(
        tests=21, clean_copy_passed=True, regenerated_research_files_match=True,
        original_records=records,
        cache_move_order_records=len(table(ROOT/"results/research/cache_move_order_raw.csv")),
        cache_move_order_summary_matches=True,
        original_record_hashes_verified=len(json.loads(
            (ROOT/"results/research/summary.json").read_text(encoding="utf8"))["source_records"]),
        build=build,
    )
    (ROOT/"report/verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    files = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and not set(p.relative_to(ROOT).parts).intersection(SKIP)
                   and p.resolve() != output.resolve())
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for p in files:
            archive.write(p, "submission/"+p.relative_to(ROOT).as_posix())
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("zip integrity failed")
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("duplicate archive path")
        for p in files:
            if archive.read("submission/"+p.relative_to(ROOT).as_posix()) != p.read_bytes():
                raise ValueError(("archive content differs", p))
        print(json.dumps(dict(zip=str(output), files=len(archive.namelist()), bytes=output.stat().st_size,
                              sha256=hashlib.sha256(output.read_bytes()).hexdigest()), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent/"实验二_正式提交版.zip")
    package(parser.parse_args().output.resolve())
