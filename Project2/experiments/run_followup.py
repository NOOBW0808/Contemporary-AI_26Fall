"""独立布局复测、置换表消融与宝藏价值扫描。运行 python -m experiments.run_followup。"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import random
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from statistics import median, geometric_mean

from experiments._paths import ALGORITHMS, REPRODUCED, source_hashes
from experiments.run_extensions import write_csv
from src.search.grid_search import astar, manhattan
from src.search.question2 import repeated_astar, reverse_dijkstra
from src.search.variants import BASELINES, VARIANTS, extension_scenario, search_variant

SEED = 20261218
GREEDY = "收益排序 Alpha-Beta"
SELECTED = "收益排序+置换表"
ABLATIONS = {
    "off": (GREEDY, "all"),
    "write_only": (SELECTED, "write_only"),
    "exact": (SELECTED, "exact"),
    "bounds": (SELECTED, "bounds"),
    "all": (SELECTED, "all"),
}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def make_map(kind, seed, size=13):
    """初始位置和宝藏均从同一连通块无放回抽取，保留其余障碍。"""
    rng = random.Random(seed)
    grid = [[1 for _ in range(size)] for _ in range(size)]
    if kind == "walls":
        for col in range(2, size - 1, 3):
            opening = rng.randrange(size - 1)
            for row in range(size):
                if row not in (opening, opening + 1):
                    grid[row][col] = None
    elif kind == "weighted":
        grid = [[rng.choice([None, 1, 1, 1, 2, 4, 8]) for _ in row] for row in grid]
    elif kind != "open":
        raise ValueError(kind)

    available = {(r, c) for r in range(size) for c in range(size) if grid[r][c] is not None}
    components = []
    while available:
        todo = [min(available)]
        available.remove(todo[0])
        for r, c in todo:
            for q in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                if q in available:
                    available.remove(q)
                    todo.append(q)
        components.append(todo)
    cells = sorted(max(components, key=len))
    names, values, _ = extension_scenario(8)
    points = dict(zip(["A", "B", *names], rng.sample(cells, 10)))
    for r, c in points.values():
        grid[r][c] = 1
    distances = {}
    for label, src in points.items():
        distances[label] = {k: astar(grid, src, dst, manhattan).cost for k, dst in points.items()}
        reference = reverse_dijkstra(grid, points.values(), src)
        # 所有关键点的进入费相同。反向路线的总费用相等。
        for target, (_, cost) in zip(points, reference.routes):
            if distances[label][target] != cost:
                raise AssertionError((label, target, cost))
    return dict(kind=kind, seed=seed, grid=grid, positions=points, values=values,
                distances=distances, starts=rng.sample([c for c in cells if c != points["B"]], 32))


def root_values(names, values, distances, depth):
    """用无剪枝的子集动态规划逐一求根行动真值，不共享被测搜索的窗口和排序。"""
    n = len(names)
    gains = {s: [values[t] - distances[s][t] for t in names] for s in ["A", "B", *names]}

    @lru_cache(None)
    def future(a, b, mask, left):
        if not left:
            return 0
        choices = [i for i in range(n) if mask & (1 << i)]
        if (depth - left) % 2:
            return min(future(a, names[i], mask ^ (1 << i), left-1) - gains[b][i] for i in choices)
        return max(future(names[i], b, mask ^ (1 << i), left-1) + gains[a][i] for i in choices)

    roots = {t: gains["A"][i] + future(t, "B", ((1 << n)-1) ^ (1 << i), depth-1)
             for i, t in enumerate(names)}
    future.cache_clear()
    return roots


def check(result, roots):
    if result.best_value != max(roots.values()) or roots[result.best_target] != result.best_value:
        raise AssertionError((result, roots))


def paired(methods, run, rng, warmups, repeats):
    order = list(methods)
    for rnd in range(1-warmups, repeats+1):
        rng.shuffle(order)
        for pos, method in enumerate(order, 1):
            start = time.perf_counter_ns()
            result = run(method)
            elapsed = time.perf_counter_ns() - start
            if rnd > 0:
                yield method, result, dict(round=rnd, execution_order=pos, ns=elapsed)


def measure_game(case, n, depth, ablation, warmups, repeats, primary_only=False):
    names = list(case["values"])[:n]
    values, distances = case["values"], case["distances"]
    roots = root_values(names, values, distances, depth)
    methods = ABLATIONS if ablation else {v: (v, "all") for v in [*BASELINES, *VARIANTS]}
    if not ablation and primary_only:
        methods = {v: methods[v] for v in ("Alpha-Beta", GREEDY, SELECTED)}
    rng = random.Random(case["seed"] * 1000 + n * 100 + depth * 10 + int(ablation))

    def solve(label):
        variant, policy = methods[label]
        return search_variant(names, values, distances, depth, variant,
                              tt_policy=policy, tt_move_first=not ablation)

    raw = []
    timings = {m: [] for m in methods}
    stats = {}
    info = dict(kind=case["kind"], seed=case["seed"], targets=n, depth=depth)
    for method, result, row in paired(methods, solve, rng, warmups, repeats):
        check(result, roots)
        counters = asdict(result.stats)
        ordering = counters.pop("ordering_ns")
        if stats.setdefault(method, counters) != counters:
            raise AssertionError("non-deterministic node counts")
        timings[method].append(row["ns"])
        raw.append(dict(**info, method=method, **row, ordering_ns=ordering,
                        target=result.best_target, value=result.best_value, **counters))
    if ablation and stats["off"]["calls"] != stats["write_only"]["calls"]:
        raise AssertionError("suppressed cache hits changed traversal")
    base = timings["off" if ablation else GREEDY]
    summary = [dict(**info, method=m, **stats[m], median_ms=median(times)/1e6,
                    paired_speedup=geometric_mean(x/y for x, y in zip(base, times)),
                    faster_rounds=sum(x > y for x, y in zip(base, times)),
                    optimal_moves="|".join(t for t, u in roots.items() if u == max(roots.values())),
                    value=max(roots.values())) for m, times in timings.items()]
    return raw, summary


def measure_paths(case, warmups, repeats):
    grid = [row[:] for row in case["grid"]]
    goal = case["positions"]["B"]
    grid[goal[0]][goal[1]] = 0  # 题二规则，仅作用于本次副本
    methods = {"astar": repeated_astar, "reverse": reverse_dijkstra}
    rows = []
    for count in (1, 4, 16, 32):
        starts = case["starts"][:count]
        expected = [astar(grid, s, goal).cost for s in starts]
        rng = random.Random(case["seed"] * 100 + count)

        def solve(method):
            return methods[method](grid, starts, goal)

        for method, result, timing in paired(methods, solve, rng, warmups, repeats):
            if len(result.routes) != count:
                raise AssertionError("missing route")
            for s, cost, (path, actual) in zip(starts, expected, result.routes):
                if (not path or path[0] != s or path[-1] != goal or actual != cost
                        or any(manhattan(a, b) != 1 for a, b in zip(path, path[1:]))
                        or sum(grid[r][c] for r, c in path[1:]) != cost):
                    raise AssertionError((s, path, cost, actual))
            rows.append(dict(kind=case["kind"], seed=case["seed"], count=count,
                             method=method, expanded=result.expanded, **timing))
    return rows


def scan(values, distances, depth=4):
    names = list(values)
    roots = root_values(names, values, distances, depth)
    plain = search_variant(names, values, distances, depth, "Alpha-Beta")
    greedy = search_variant(names, values, distances, depth, GREEDY)
    check(plain, roots)
    check(greedy, roots)
    optimal = [t for t, u in roots.items() if u == max(roots.values())]
    return dict(**values, depth=depth, **{"U_"+t: u for t, u in roots.items()},
                optimal="|".join(optimal), value=max(roots.values()),
                original_calls=plain.stats.calls, sorted_calls=greedy.stats.calls,
                delta=greedy.stats.calls - plain.stats.calls)


def value_study(output):
    names, values, distances = extension_scenario(4)
    sweep = [scan(dict(values, T3=v), distances, h) for v in range(21) for h in (2, 4)]
    write_csv(output/"t3_sweep.csv", sweep)
    rows = [scan(dict(zip(names, v)), distances) for v in itertools.product(range(1, 13), repeat=4)]
    write_csv(output/"value_grid.csv", rows)
    # 选择即时最优、整局最优均唯一，且先试的行动不同的最大退化例。并列取字典序首个。
    def distinct(row):
        gains = [row[t] - distances["A"][t] for t in names]
        return (gains.count(max(gains)) == 1 and "|" not in row["optimal"]
                and names[gains.index(max(gains))] != row["optimal"])

    worst = max((r for r in rows if distinct(r)), key=lambda r: r["delta"])
    changed = {t: worst[t] for t in names}
    traces = {}
    for variant in ("Alpha-Beta", GREEDY):
        trace = []
        search_variant(names, changed, distances, 4, variant, root_trace=trace)
        traces[variant] = trace
    save(output/"counterexample.json", dict(case=worst, traces=traces,
         fewer=sum(r["delta"] < 0 for r in rows), equal=sum(r["delta"] == 0 for r in rows),
         more=sum(r["delta"] > 0 for r in rows), max_delta=max(r["delta"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPRODUCED/"followup")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--studies", nargs="+", choices=("heldout", "ablation", "paths", "values"),
                        default=["heldout", "ablation", "paths", "values"],
                        help="选择采集组，报告正文默认只需 heldout ablation values")
    parser.add_argument("--methods", choices=("all", "primary"), default="all",
                        help="primary 在独立布局上只比较原顺序、收益排序和排序加表")
    args = parser.parse_args()
    if args.repeats < 3 or args.warmups < 0:
        parser.error("need >=3 repeats and >=0 warmups")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    cases = [make_map(kind, SEED+i) for i, kind in enumerate(("open", "walls", "weighted")*4)]
    save(output/"cases.json", cases)
    files = [Path(__file__), *(ALGORITHMS/f for f in ("variants.py", "grid_search.py", "question2.py", "question4.py"))]
    save(output/"metadata.json", dict(seed=SEED, warmups=args.warmups, repeats=args.repeats,
         python=platform.python_version(), platform=platform.platform(), source_hashes=source_hashes(*files),
         studies=args.studies, methods=args.methods, selected=SELECTED, baseline=GREEDY, timer="perf_counter_ns", ablation_move_first=False,
         game_timing="Fresh table, ordering and stats included. Matrix and validation excluded.",
         path_timing="Shared input checks, preparation and path recovery included. Validation excluded."))
    records = {k: [] for k in ("heldout", "ablation", "heldout_raw", "ablation_raw", "paths_raw")}
    for case in cases:
        for study, n, depth in (("heldout", 8, 4), ("heldout", 8, 6), ("heldout", 8, 8),
                                ("ablation", 6, 6), ("ablation", 8, 8)):
            if study not in args.studies:
                continue
            raw, summary = measure_game(case, n, depth, study == "ablation", args.warmups, args.repeats,
                                        primary_only=args.methods == "primary")
            records[study].extend(summary)
            records[study+"_raw"].extend(raw)
        if "paths" in args.studies:
            records["paths_raw"].extend(measure_paths(case, args.warmups, args.repeats))
        print(case["seed"], case["kind"], "passed", flush=True)
    for key, rows in records.items():
        if rows:
            write_csv(output/(key+".csv"), rows)
    if "values" in args.studies:
        value_study(output)
    print("All comparisons verified:", output)


if __name__ == "__main__":
    main()
