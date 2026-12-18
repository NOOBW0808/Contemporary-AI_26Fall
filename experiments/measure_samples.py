"""官方题一、题二样例启发函数配对比较；结果写入独立目录。"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.search import grid_search as lab
from src.search.question1 import MAZE_SAMPLE
from src.search.question2 import WEIGHTED_SAMPLE, weighted_safe_heuristic
from experiments.search_experiments import median_iqr
from experiments._paths import ALGORITHMS, EXPERIMENTS, REPRODUCED, source_hashes


SEED = 20261210
TZ = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="milliseconds")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_result(result: lab.AStarResult, grid: lab.Grid, start: lab.Position,
                 goal: lab.Position, expected_cost: int) -> None:
    path = result.path
    if not path or path[0] != start or path[-1] != goal:
        raise AssertionError("路径起点或终点不正确")
    if any(not (0 <= r < len(grid) and 0 <= c < len(grid[0])) or grid[r][c] is None
           for r, c in path):
        raise AssertionError("路径经过障碍或越界")
    if any(lab.manhattan(a, b) != 1 for a, b in zip(path, path[1:])):
        raise AssertionError("路径含非四邻接移动")
    path_cost = sum(grid[r][c] for r, c in path[1:])
    if result.cost != expected_cost or path_cost != expected_cost:
        raise AssertionError(f"代价错误：{result.cost=}, {path_cost=}, {expected_cost=}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPRODUCED / "sample_comparison")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 2:
        parser.error("预热次数不可为负，正式轮数至少为 2")
    maze = lab.char_grid_to_costs(MAZE_SAMPLE)
    weighted = lab.char_grid_to_costs(WEIGHTED_SAMPLE, goal_free=True)
    cases = [
        ("题一迷宫样例", "h=0", maze, (0, 0), (3, 4)),
        ("题一迷宫样例", "Manhattan", maze, (0, 0), (3, 4)),
        ("题二加权样例", "h=0", weighted, (0, 0), (4, 4)),
        ("题二加权样例", "安全下界", weighted, (0, 0), (4, 4)),
    ]
    minimum = min(cost for r, row in enumerate(weighted) for c, cost in enumerate(row)
                  if cost is not None and (r, c) != (4, 4))
    if minimum != 1 or weighted[4][4] != 0:
        raise AssertionError("题二样例的非终点下界或终点代价不符合预期")

    def run(case: tuple) -> lab.AStarResult:
        label, method, grid, start, goal = case
        heuristic = (weighted_safe_heuristic(grid, goal) if method == "安全下界"
                     else lab.manhattan if method == "Manhattan" else lab.zero_heuristic)
        return lab.astar(grid, start, goal, heuristic)

    started_at = now_iso()
    for case in cases:
        for _ in range(args.warmups):
            result = run(case)
            check_result(result, case[2], case[3], case[4], 7)

    rng = random.Random(SEED)
    raw: list[dict[str, object]] = []
    for round_no in range(1, args.repeats + 1):
        shuffled = cases.copy()
        rng.shuffle(shuffled)
        for order, case in enumerate(shuffled, 1):
            started_ns = time.perf_counter_ns()
            result = run(case)
            elapsed_ns = time.perf_counter_ns() - started_ns
            check_result(result, case[2], case[3], case[4], 7)
            raw.append({
                "round": round_no, "execution_order": order,
                "case": case[0], "heuristic": case[1], "elapsed_ns": elapsed_ns,
                "elapsed_ms": elapsed_ns / 1_000_000, "cost": result.cost,
                "path_steps": len(result.path) - 1, "expanded": result.stats.expanded,
                "generated": result.stats.generated, "popped": result.stats.popped,
                "stale_popped": result.stats.stale_popped, "path_valid": True,
                "path": " -> ".join(f"({r},{c})" for r, c in result.path),
            })
    ended_at = now_iso()

    summary: list[dict[str, object]] = []
    for case in cases:
        samples = [row for row in raw if row["case"] == case[0] and row["heuristic"] == case[1]]
        values = [int(row["elapsed_ns"]) / 1_000_000 for row in samples]
        median, iqr = median_iqr(values)
        counts = {(r["cost"], r["path_steps"], r["expanded"], r["generated"], r["popped"]) for r in samples}
        if len(counts) != 1:
            raise AssertionError(f"确定性搜索的计数不一致：{case[:2]}")
        first = samples[0]
        summary.append({"case": case[0], "heuristic": case[1], "cost": first["cost"],
                        "path_steps": first["path_steps"], "expanded": first["expanded"],
                        "generated": first["generated"], "popped": first["popped"],
                        "median_ms": median, "iqr_ms": iqr, "repeats": args.repeats})

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "raw_rounds.csv", raw)
    write_csv(args.output / "summary.csv", summary)
    metadata = {
        "measurement_started_at": started_at,
        "measurement_ended_at": ended_at,
        "timezone": "UTC+08:00",
        "python": platform.python_version(), "os": platform.platform(),
        "processor": platform.processor(),
        "seed": SEED, "warmups_per_case": args.warmups,
        "paired_rounds": args.repeats, "cases_per_round": len(cases),
        "round_order": "random shuffle of all four case/heuristic combinations, using Python random.Random(seed)",
        "timer": "time.perf_counter_ns",
        "timer_includes": "heuristic selection and preparation (weighted safe lower-bound scan), A* input validation, search, path reconstruction",
        "timer_excludes": "one-time grid parsing, post-search path/optimal-cost validation, CSV/JSON writing",
        "weighted_non_goal_minimum": minimum, "weighted_goal_entry_cost": weighted[4][4],
        "neighbor_order": lab.DIRECTIONS, "astar_tie_break": "(f, h, insertion_sequence)",
        "metrics": {"expanded": "valid popped non-goal nodes expanded", "generated": "successful heap insertions, including start", "popped": "heap removals, including target and stale entries", "iqr_ms": "Q3 minus Q1; inclusive quartiles"},
        "validation": "each run: expected optimal cost 7, valid endpoints, passable cells, 4-neighbor steps and sum of entry costs",
        "sha256": source_hashes(
            ALGORITHMS / "grid_search.py", ALGORITHMS / "question1.py", ALGORITHMS / "question2.py",
            EXPERIMENTS / "search_experiments.py", Path(__file__),
        ),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in summary:
        print(f"{row['case']} / {row['heuristic']}: cost={row['cost']} steps={row['path_steps']} expanded={row['expanded']} generated={row['generated']} median={row['median_ms']:.6f} ms IQR={row['iqr_ms']:.6f} ms")
    print(f"保存至：{args.output.resolve()}")


if __name__ == "__main__":
    main()
