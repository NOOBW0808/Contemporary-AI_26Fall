"""报告四条研究线的入口，区分读取原始记录与重新采集。"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from experiments._paths import PROJECT_ROOT, REPRODUCED, RESULTS
from experiments.ordering_study import write_study
from experiments.run_followup import GREEDY, SELECTED
from experiments.summarize_followup import (
    ablation, game_summary, layouts, read, sweep, verify_values,
)
from experiments.run_extensions import write_csv


def build(source, output):
    """读取已有记录，不重新测量，不覆盖原始计时。"""
    if output.resolve() in (source.resolve(), (source/"followup").resolve(), (source/"path_extensions").resolve()):
        raise ValueError("output must be separate from the source records")
    output.mkdir(parents=True, exist_ok=True)
    folder = source/"followup"
    repeats = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))["repeats"]
    summary = {study: game_summary(folder, study, repeats) for study in ("heldout", "ablation")}
    verify_values(read(folder, "value_grid"), read(folder, "t3_sweep"))
    # 图表函数读取复制后的精简 CSV，只写入本次输出目录。
    for name in ("heldout", "t3_sweep"):
        write_csv(output/(name+".csv"), read(folder, name))
    layouts(output)
    ablation(output, summary)
    sweep(output)
    comparison = []
    for h in ("4", "6", "8"):
        stats = summary["heldout"][h]
        trial = stats[SELECTED]
        comparison.append(dict(
            depth=int(h), maps=12, baseline_calls=stats[GREEDY]["calls"],
            tt_calls=trial["calls"], paired_faster_maps=trial["faster_maps"],
            median_faster_maps=trial["median_wins"], paired_speedup=trial["speedup"],
            interval_low=trial["map_interval"][0], interval_high=trial["map_interval"][1],
        ))
    write_csv(output/"heldout_comparison.csv", comparison)
    ablations = [dict(targets=int(n), policy=policy, **stats)
                 for n, group in summary["ablation"].items() for policy, stats in group.items()]
    write_csv(output/"cache_ablation.csv", ablations)
    tie = [r for r in read(source/"path_extensions", "summary") if r["experiment"] == "tie_break"]
    write_csv(output/"tie_break.csv", tie)
    factorial = write_study(output)
    summary["ordering_factorial"] = factorial
    summary["ordering"] = json.loads((folder/"counterexample.json").read_text(encoding="utf-8"))
    summary["source_records"] = {
        p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source.rglob("*")) if p.is_file() and p.suffix in (".csv", ".json")
        and "research" not in p.relative_to(source).parts
    }
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Verified saved records and generated four-line research outputs:", output)


def run(output, warmups, repeats, include_appendix):
    """重采集主要对照，附录实验需显式开启。"""
    output.mkdir(parents=True, exist_ok=True)
    commands = [
        ["-m", "experiments.run_path_experiments", "--studies",
         *(["tie_break", "bidirectional", "batch"] if include_appendix else ["tie_break"]),
         "--warmups", str(warmups), "--repeats", str(repeats),
         "--output", str(output/"path_extensions")],
        ["-m", "experiments.run_followup", "--studies", "heldout", "ablation", "values",
         *(["paths"] if include_appendix else []),
         "--methods", "primary",
         "--warmups", str(warmups), "--repeats", str(repeats),
         "--output", str(output/"followup")],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=PROJECT_ROOT, check=True)
    build(output, output/"research")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    saved = sub.add_parser("build", help="核验随附数据并生成正文图表，不采集计时")
    saved.add_argument("--source", type=Path, default=RESULTS)
    saved.add_argument("--output", type=Path, default=REPRODUCED/"research")
    fresh = sub.add_parser("run", help="重新采集正文研究线")
    fresh.add_argument("--output", type=Path, default=REPRODUCED)
    fresh.add_argument("--warmups", type=int, default=2)
    fresh.add_argument("--repeats", type=int, default=11)
    fresh.add_argument("--include-appendix", action="store_true")
    args = parser.parse_args()
    if args.action == "build":
        build(args.source.resolve(), args.output.resolve())
    else:
        if args.repeats < 3 or args.warmups < 0:
            parser.error("repeats must be >=3 and warmups >=0")
        run(args.output.resolve(), args.warmups, args.repeats, args.include_appendix)


if __name__ == "__main__":
    main()
