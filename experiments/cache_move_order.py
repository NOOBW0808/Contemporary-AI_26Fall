"""在同一批八宝藏布局上分离置换表和表内行动优先。"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from experiments._paths import REPRODUCED, RESULTS
from experiments.run_extensions import write_csv
from experiments.run_followup import GREEDY, SELECTED, check, paired, root_values
from src.search.variants import search_variant

WARMUPS = 2
REPEATS = 11
DEPTHS = (4, 6, 8)
METHODS = {
    "off": (GREEDY, False),
    "table": (SELECTED, False),
    "table_move_first": (SELECTED, True),
}


def measure(cases):
    records = []
    for case in cases:
        values, distances = case["values"], case["distances"]
        names = list(values)
        for depth in DEPTHS:
            roots = root_values(names, values, distances, depth)

            def solve(method):
                variant, move_first = METHODS[method]
                return search_variant(names, values, distances, depth, variant,
                                      tt_move_first=move_first)

            rng = random.Random(case["seed"] * 1000 + depth)
            for method, result, row in paired(METHODS, solve, rng, WARMUPS, REPEATS):
                check(result, roots)
                records.append(dict(kind=case["kind"], seed=case["seed"], depth=depth,
                                    method=method, **row, value=result.best_value,
                                    best_target=result.best_target, calls=result.stats.calls,
                                    tt_hits=result.stats.tt_hits))
    return records


def summarize(records, cases):
    groups = defaultdict(dict)
    for row in records:
        key = int(row["depth"]), int(row["seed"]), row["method"]
        round_number = int(row["round"])
        if round_number in groups[key]:
            raise ValueError(f"duplicate record: {key}, round {round_number}")
        groups[key][round_number] = row

    summary = []
    for depth in DEPTHS:
        time_ratios = defaultdict(list)
        counts = defaultdict(list)
        for case in cases:
            batch = {m: groups.pop((depth, case["seed"], m)) for m in METHODS}
            for method, rounds in batch.items():
                if set(rounds) != set(range(1, REPEATS + 1)):
                    raise ValueError(f"incomplete rounds: {depth}, {case['seed']}, {method}")
                calls = {int(r["calls"]) for r in rounds.values()}
                if len(calls) != 1 or any(r["kind"] != case["kind"] for r in rounds.values()):
                    raise ValueError(f"inconsistent counters or layout: {depth}, {case['seed']}, {method}")
                counts[method].append(calls.pop())
            for r in range(1, REPEATS + 1):
                if sorted(int(group[r]["execution_order"]) for group in batch.values()) != [1, 2, 3]:
                    raise ValueError(f"invalid execution order: {depth}, {case['seed']}, {r}")
                if len({int(group[r]["value"]) for group in batch.values()}) != 1:
                    raise ValueError(f"different game values: {depth}, {case['seed']}, {r}")
            for base, trial in (("off", "table"), ("table", "table_move_first")):
                time_ratios[trial].append(geometric_mean(
                    int(batch[base][i]["ns"]) / int(batch[trial][i]["ns"])
                    for i in range(1, REPEATS + 1)
                ))
        row = dict(depth=depth, layouts=len(cases), **{
            f"{m}_median_calls": median(counts[m]) for m in METHODS
        })
        for m, ratios in time_ratios.items():
            row[f"{m}_paired_speedup"] = geometric_mean(ratios)
            row[f"{m}_faster_layouts"] = sum(ratio > 1 for ratio in ratios)
        summary.append(row)
    if groups:
        raise ValueError(f"unexpected groups: {list(groups)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-raw", type=Path, help="根据已有逐轮记录重算汇总")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "cache_move_order")
    args = parser.parse_args()
    cases = json.loads((RESULTS / "followup/cases.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.from_raw:
        with args.from_raw.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
    else:
        records = measure(cases)
        write_csv(args.output / "cache_move_order_raw.csv", records)
    write_csv(args.output / "cache_move_order.csv", summarize(records, cases))


if __name__ == "__main__":
    main()
