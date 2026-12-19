"""实测 A* 同分消融、双向 BFS、同终点批量查询并生成图表。"""

import argparse
import json
import platform
import random
import statistics
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

from src.search.grid_search import astar, char_grid_to_costs, manhattan, zero_heuristic
from src.search.question1 import MAZE_SAMPLE, bfs, bidirectional_bfs
from src.search.question2 import repeated_astar, reverse_dijkstra
from experiments._paths import ALGORITHMS, EXPERIMENTS, REPRODUCED, source_hashes
from experiments.search_experiments import _svg_bars, open_grid, random_weighted_grid, winding_grid, write_csv
SEED = 20261212


def check_route(grid, start, goal, path, cost, expected):
    if cost != expected:
        raise ValueError(f"Non-optimal cost for {start} -> {goal}: {cost} != {expected}")
    if cost is None:
        if path:
            raise ValueError("Unreachable start returned a path")
        return
    if (
        not path or path[0] != start or path[-1] != goal
        or any(not (0 <= r < len(grid) and 0 <= c < len(grid[0])) or grid[r][c] is None for r, c in path)
        or any(manhattan(u, v) != 1 for u, v in zip(path, path[1:]))
        or sum(grid[r][c] for r, c in path[1:]) != cost
    ):
        raise ValueError(f"Invalid path for {start} -> {goal}")


def maze_metrics(grid, start, goal, expected, result):
    check_route(grid, start, goal, result.path, result.cost, expected)
    return {
        "costs": json.dumps([result.cost]), "unreachable": int(result.cost is None),
        "expanded": result.stats.expanded, "generated": result.stats.generated,
        "peak_frontier": result.stats.peak_frontier,
    }


def batch_metrics(grid, starts, goal, expected, result):
    if len(result.routes) != len(starts):
        raise ValueError("Missing batch results")
    costs = []
    for start, (path, cost), target_cost in zip(starts, result.routes, expected):
        check_route(grid, start, goal, path, cost, target_cost)
        costs.append(cost)
    return {
        "costs": json.dumps(costs), "unreachable": costs.count(None),
        "expanded": result.expanded, "generated": "", "peak_frontier": "",
    }


def measure(experiment, scenario, queries, methods, describe, rng, warmups, repeats):
    for method in methods.values():
        for _ in range(warmups):
            method()
    records = []
    for round_no in range(1, repeats + 1):
        order = list(methods)
        rng.shuffle(order)
        results = []
        for name in order:
            method = methods[name]
            started = time.perf_counter_ns()
            result = method()
            elapsed_ns = time.perf_counter_ns() - started
            results.append((name, elapsed_ns, result))
        for position, (name, elapsed_ns, result) in enumerate(results, 1):
            records.append({
                "experiment": experiment, "scenario": scenario, "queries": queries,
                "method": name, "round": round_no, "order": position,
                "elapsed_ns": elapsed_ns, **describe(result),
            })
    return records


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["experiment"], row["scenario"], row["queries"], row["method"]].append(row)
    summary = []
    for group in groups.values():
        first = group[0]
        samples = [row["elapsed_ns"] / 1e6 for row in group]
        median = statistics.median(samples)
        q1, _, q3 = statistics.quantiles(samples, method="inclusive") if len(samples) > 1 else (median,) * 3
        summary.append({
            key: first[key] for key in (
                "experiment", "scenario", "queries", "method", "costs",
                "unreachable", "expanded", "generated", "peak_frontier",
            )
        } | {"repeats": len(samples), "median_ms": median, "q1_ms": q1, "q3_ms": q3, "iqr_ms": q3 - q1})
    return summary


def draw(output, rows, experiment, filename, title, methods, *, timing=False):
    if not any(row["experiment"] == experiment for row in rows):
        return
    lookup = {
        (row["scenario"], row["queries"], row["method"]): row
        for row in rows if row["experiment"] == experiment
    }
    groups = list(dict.fromkeys((scenario, queries) for scenario, queries, _ in lookup))

    def panel(heading, group_keys, height=500):
        labels = [f"{count} 个起点" if timing else name for name, count in group_keys]
        ordered = [[lookup[(*group, key)] for group in group_keys] for key in methods]
        metric = "median_ms" if timing else "expanded"
        series = [(label, [row[metric] for row in group]) for label, group in zip(methods.values(), ordered)]
        intervals = [[(row["q1_ms"], row["q3_ms"]) for row in group] for group in ordered] if timing else None
        return _svg_bars(heading, labels, series, "端到端耗时 / ms" if timing else "扩展节点次数",
                         height=height, intervals=intervals)

    if timing:
        height = 330
        scenarios = list(dict.fromkeys(name for name, _ in groups))
        panels = []
        for index, scenario in enumerate(scenarios):
            subset = [group for group in groups if group[0] == scenario]
            svg = panel(f"{title} · {scenario}", subset, height)
            panels.append(svg.replace("<svg ", f'<svg y="{index * height}" ', 1))
        full_height = height * len(panels)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{full_height}" '
               f'viewBox="0 0 1000 {full_height}">' + "".join(panels) + "</svg>")
    else:
        svg = panel(title, groups)
    (output / filename).write_text(svg, encoding="utf-8")


def run(output, warmups, repeats, studies=("tie_break", "bidirectional", "batch")):
    rng = random.Random(SEED)
    records = []
    inputs = {"maze": {}, "batch": {}}
    blocked = open_grid(31)
    for row in blocked:
        row[15] = None
    sample = ("官方样例", char_grid_to_costs(MAZE_SAMPLE), (0, 0), (3, 4))
    open_case = ("开放图", open_grid(31), (0, 0), (30, 30))
    winding = ("交错墙", winding_grid(31), (0, 0), (30, 30))
    maze_cases = [
        sample, open_case, winding,
        ("内侧开放图", open_grid(61), (30, 15), (30, 45)),
        ("直走廊", open_grid(31)[:1], (0, 0), (0, 30)),
        ("隔墙无解", blocked, (0, 0), (30, 30)),
    ]
    for name, grid, start, goal in maze_cases:
        if "bidirectional" not in studies and ("tie_break" not in studies or name not in ("官方样例", "开放图", "交错墙")):
            continue
        expected = astar(grid, start, goal).cost
        inputs["maze"][name] = {"grid": grid, "start": start, "goal": goal, "cost": expected}
        describe = partial(maze_metrics, grid, start, goal, expected)
        if "tie_break" in studies and name in ("官方样例", "开放图", "交错墙"):
            methods = {
                f"{label}_{tie}": partial(astar, grid, start, goal, heuristic, tie_break=tie)
                for label, heuristic in (("zero", zero_heuristic), ("manhattan", manhattan))
                for tie in ("fifo", "small_h")
            }
            records.extend(measure("tie_break", name, 1, methods, describe, rng, warmups, repeats))
        methods = {
            "bfs": partial(bfs, grid, start, goal),
            "bidirectional_bfs": partial(bidirectional_bfs, grid, start, goal),
            "astar": partial(astar, grid, start, goal, manhattan),
        }
        if "bidirectional" in studies:
            records.extend(measure("bidirectional", name, 1, methods, describe, rng, warmups, repeats))

    grid = random_weighted_grid(41, SEED)
    goal = (40, 40)
    candidates = [(r, c) for r in range(41) for c in range(41) if (r, c) != goal]
    layouts = {
        "终点附近": sorted(candidates, key=lambda point: manhattan(point, goal))[:64],
        "全图分散": random.Random(SEED + 1).sample(candidates, 64),
    }
    for name, starts in layouts.items():
        if "batch" not in studies:
            continue
        costs = [astar(grid, start, goal).cost for start in starts]
        inputs["batch"][name] = {"grid": grid, "goal": goal, "starts": starts, "costs": costs}
        for count in (1, 4, 16, 64):
            prefix = starts[:count]
            methods = {
                "repeated_astar": partial(repeated_astar, grid, prefix, goal),
                "reverse_dijkstra": partial(reverse_dijkstra, grid, prefix, goal),
            }
            describe = partial(batch_metrics, grid, prefix, goal, costs[:count])
            records.extend(measure("batch", name, count, methods, describe, rng, warmups, repeats))

    rows = summarize(records)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "raw_rounds.csv", records)
    write_csv(output / "summary.csv", rows)
    (output / "cases.json").write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
    metadata = {
        "python": platform.python_version(), "os": platform.platform(), "processor": platform.processor(),
        "seed": SEED, "warmups": warmups, "repeats": repeats, "studies": list(studies), "neighbor_order": "up, left, right, down",
        "timing": "input validation once per method call, preparation, search, and all returned paths",
        "excluded": "map generation, answer oracle, per-round validation, and CSV/SVG output",
        "expanded": "nodes whose successors are scanned, counting both sides for bidirectional BFS",
        "peak_frontier": "maximum stored queue or heap entries, sum of both queues for bidirectional BFS",
        "source_sha256": source_hashes(
            ALGORITHMS / "grid_search.py", ALGORITHMS / "question1.py", ALGORITHMS / "question2.py",
            EXPERIMENTS / "search_experiments.py", Path(__file__),
        ),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    draw(output, rows, "tie_break", "astar_tie_break.svg", "A* 启发函数与同分规则", {
        "zero_fifo": "h=0 / FIFO", "zero_small_h": "h=0 / 小 h",
        "manhattan_fifo": "Manhattan / FIFO", "manhattan_small_h": "Manhattan / 小 h",
    })
    draw(output, rows, "bidirectional", "bidirectional_bfs.svg", "单位代价迷宫的扩展量", {
        "bfs": "单向 BFS", "bidirectional_bfs": "双向 BFS", "astar": "Manhattan A*",
    })
    draw(output, rows, "batch", "same_goal_batch.svg", "同终点加权查询的端到端耗时", {
        "repeated_astar": "逐起点 A*", "reverse_dijkstra": "一次反向 Dijkstra",
    }, timing=True)
    print(f"已核验 {len(records)} 次正式运行，结果已写入 {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--output", type=Path, default=REPRODUCED / "path_extensions")
    parser.add_argument("--studies", nargs="+", choices=("tie_break", "bidirectional", "batch"),
                        default=["tie_break", "bidirectional", "batch"])
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups 必须非负，repeats 必须为正")
    run(args.output, args.warmups, args.repeats, args.studies)


if __name__ == "__main__":
    main()
