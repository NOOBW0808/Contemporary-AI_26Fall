"""四题基础对照、计时、CSV 与图表。由 search_lab.py 提供命令入口。"""

from __future__ import annotations

import csv
import html
import json
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Optional, Sequence
from xml.sax.saxutils import escape

from experiments._paths import ALGORITHMS, source_hashes

from src.search.grid_search import (
    DIRECTIONS, AStarResult, Grid, Heuristic, Position, astar,
    char_grid_to_costs, manhattan, zero_heuristic,
)
from src.search.question1 import MAZE_SAMPLE
from src.search.question2 import WEIGHTED_SAMPLE, weighted_safe_heuristic
from src.search.question3 import TreeNode, alpha_beta_tree, minimax_tree, ordering_demo_tree, sample_tree
from src.search.question4 import (
    LOCATIONS, GameResult, treasure_distance_matrix, treasure_root_details, treasure_search,
)


def sample_astar_results() -> tuple[AStarResult, AStarResult]:
    maze_grid = char_grid_to_costs(MAZE_SAMPLE)
    maze = astar(maze_grid, (0, 0), (3, 4), manhattan)

    weighted_grid = char_grid_to_costs(WEIGHTED_SAMPLE, goal_free=True)
    weighted_h = weighted_safe_heuristic(weighted_grid, (4, 4))
    weighted = astar(weighted_grid, (0, 0), (4, 4), weighted_h)
    return maze, weighted


def open_grid(size: int) -> list[list[Optional[int]]]:
    return [[1 for _ in range(size)] for _ in range(size)]


def winding_grid(size: int) -> list[list[Optional[int]]]:
    grid: list[list[Optional[int]]] = open_grid(size)
    for col in range(2, size - 1, 2):
        gap = 1 if (col // 2) % 2 else size - 2
        for row in range(size):
            if row != gap:
                grid[row][col] = None
    return grid


def random_weighted_grid(size: int, seed: int) -> list[list[Optional[int]]]:
    rng = random.Random(seed)
    grid: list[list[Optional[int]]] = [
        [rng.randint(1, 9) for _ in range(size)] for _ in range(size)
    ]
    grid[0][0] = 1
    grid[-1][-1] = 0  # 与题目加权样例一致：终点进入免费。
    return grid


def zero_cost_corridor(size: int) -> list[list[Optional[int]]]:
    grid = [[1 for _ in range(size)] for _ in range(size)]
    for col in range(size):
        grid[-1][col] = 0
    for row in range(size):
        grid[row][-1] = 0
    return grid


def benchmark_call(
    function: Callable[[], object], repeats: int, warmups: int
) -> tuple[object, list[float]]:
    for _ in range(warmups):
        function()
    samples_ms: list[float] = []
    last_result: object = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        last_result = function()
        samples_ms.append((time.perf_counter_ns() - started) / 1_000_000)
    return last_result, samples_ms


def median_iqr(samples: Sequence[float]) -> tuple[float, float]:
    median = statistics.median(samples)
    if len(samples) < 2:
        return median, 0.0
    quartiles = statistics.quantiles(samples, n=4, method="inclusive")
    return median, quartiles[2] - quartiles[0]


def astar_benchmark_cases() -> list[tuple[str, Grid, Position, Position, Heuristic]]:
    unit_open = open_grid(31)
    unit_winding = winding_grid(31)
    weighted = random_weighted_grid(25, seed=20261209)
    zero_corridor = zero_cost_corridor(15)
    return [
        ("开放地图 31x31", unit_open, (0, 0), (30, 30), manhattan),
        ("交错墙体 31x31", unit_winding, (0, 0), (30, 30), manhattan),
        (
            "加权地图 25x25", weighted, (0, 0), (24, 24),
            weighted_safe_heuristic(weighted, (24, 24)),
        ),
        (
            "零费用通道 15x15", zero_corridor, (14, 0), (0, 14),
            weighted_safe_heuristic(zero_corridor, (0, 14)),
        ),
    ]


def run_astar_benchmarks(repeats: int, warmups: int) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for label, grid, start, goal, informed in astar_benchmark_cases():
        for heuristic_name, heuristic in (("h=0", zero_heuristic), ("安全启发", informed)):
            prepare_samples: list[float] = []

            def run() -> AStarResult:
                started = time.perf_counter_ns()
                prepared = (
                    weighted_safe_heuristic(grid, goal)
                    if heuristic_name == "安全启发" and label.startswith(("加权", "零费用"))
                    else heuristic
                )
                prepare_samples.append((time.perf_counter_ns() - started) / 1_000_000)
                return astar(grid, start, goal, prepared)

            measured, samples = benchmark_call(
                run,
                repeats,
                warmups,
            )
            assert isinstance(measured, AStarResult)
            median_ms, iqr_ms = median_iqr(samples)
            prepare_median_ms, _ = median_iqr(prepare_samples[-repeats:])
            records.append(
                {
                    "case": label,
                    "heuristic": heuristic_name,
                    "cost": measured.cost,
                    "path_steps": max(0, len(measured.path) - 1),
                    "expanded": measured.stats.expanded,
                    "generated": measured.stats.generated,
                    "median_ms": median_ms,
                    "iqr_ms": iqr_ms,
                    "heuristic_prepare_median_ms": prepare_median_ms,
                    "time_samples_ms": ";".join(f"{sample:.6f}" for sample in samples),
                }
            )
    return records


def run_tree_order_records(repeats: int, warmups: int) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for case_name, tree in (("给定样例", sample_tree()), ("自设排序树", ordering_demo_tree())):
        for order in ("forward", "reverse"):
            for algorithm_name, algorithm in (
                ("Minimax", minimax_tree),
                ("Alpha-Beta", alpha_beta_tree),
            ):
                measured, samples = benchmark_call(
                    lambda algorithm=algorithm, tree=tree, order=order: algorithm(tree, order),
                    repeats, warmups,
                )
                result, stats = measured
                median_ms, iqr_ms = median_iqr(samples)
                records.append(
                    {
                        "case": case_name,
                        "algorithm": algorithm_name,
                        "order": "正序" if order == "forward" else "逆序",
                        "value": result,
                        "calls": stats.calls,
                        "leaves": stats.leaves,
                        "pruned_children": stats.pruned_children,
                        "median_ms": median_ms,
                        "iqr_ms": iqr_ms,
                        "time_samples_ms": ";".join(f"{sample:.6f}" for sample in samples),
                    }
                )
    return records


def run_treasure_benchmarks(repeats: int, warmups: int) -> tuple[
    list[dict[str, object]], dict[str, dict[str, Optional[int]]]
]:
    distances = treasure_distance_matrix()
    records: list[dict[str, object]] = []
    for depth in (2, 4):
        for order in ("input", "reverse", "greedy"):
            for use_alpha_beta, algorithm_name in ((False, "Minimax"), (True, "Alpha-Beta")):
                run = lambda depth=depth, order=order, use_alpha_beta=use_alpha_beta: treasure_search(
                    distances,
                    depth,
                    use_alpha_beta=use_alpha_beta,
                    order=order,
                )
                for _ in range(warmups):
                    run()
                samples: list[float] = []
                ordering_samples: list[float] = []
                measured: GameResult
                for _ in range(repeats):
                    started = time.perf_counter_ns()
                    measured = run()
                    samples.append((time.perf_counter_ns() - started) / 1_000_000)
                    ordering_samples.append(measured.stats.ordering_ns / 1_000_000)
                assert isinstance(measured, GameResult)
                median_ms, iqr_ms = median_iqr(samples)
                ordering_median_ms, ordering_iqr_ms = median_iqr(ordering_samples)
                records.append(
                    {
                        "depth": depth,
                        "algorithm": algorithm_name,
                        "order": {"input": "原顺序", "reverse": "逆序", "greedy": "即时净收益降序"}[order],
                        "best_target": measured.best_target,
                        "best_value": measured.best_value,
                        "calls": measured.stats.calls,
                        "leaves": measured.stats.leaves,
                        "pruned_children": measured.stats.pruned_children,
                        "ordering_median_ms": ordering_median_ms,
                        "ordering_iqr_ms": ordering_iqr_ms,
                        "median_ms": median_ms,
                        "iqr_ms": iqr_ms,
                        "time_samples_ms": ";".join(f"{sample:.6f}" for sample in samples),
                        "ordering_samples_ms": ";".join(f"{sample:.6f}" for sample in ordering_samples),
                    }
                )
    return records, distances


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_distance_csv(
    path: Path, distances: dict[str, dict[str, Optional[int]]]
) -> None:
    labels = list(LOCATIONS)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["from/to", *labels])
        for source in labels:
            writer.writerow(
                [source, *(distances[source][target] for target in labels)]
            )


def _svg_bars(
    title: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float]]],
    y_label: str,
    *,
    width: int = 1000,
    height: int = 500,
    intervals: Optional[Sequence[Sequence[tuple[float, float]]]] = None,
) -> str:
    colors = ("#3366cc", "#e67e22", "#2a9d75", "#b04a8b", "#8095a8", "#cf4b45")
    left, right, top, bottom = 82, 28, 75, 110
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_value = max((value for _, values in series for value in values), default=1.0)
    if intervals:
        max_value = max(max_value, max(high for group in intervals for _, high in group))
    max_value = max(1.0, max_value * 1.12)
    group_width = plot_width / max(1, len(categories))
    bar_width = min(34.0, group_width / (len(series) + 1.5))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#243447}.small{font-size:12px}.label{font-size:13px}</style>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="20" font-weight="700">{escape(title)}</text>',
    ]
    for tick in range(5):
        value = max_value * tick / 4
        y = top + plot_height - plot_height * tick / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e4e9ef"/>')
        parts.append(f'<text class="small" x="{left-10}" y="{y+4:.1f}" text-anchor="end">{value:.1f}</text>')
    parts.append(f'<text x="18" y="{top + plot_height/2:.1f}" transform="rotate(-90 18 {top + plot_height/2:.1f})" text-anchor="middle" font-size="13">{escape(y_label)}</text>')
    for category_index, category in enumerate(categories):
        center = left + group_width * (category_index + 0.5)
        series_width = len(series) * bar_width
        start_x = center - series_width / 2
        for series_index, (name, values) in enumerate(series):
            value = values[category_index]
            bar_height = plot_height * value / max_value
            x = start_x + series_index * bar_width
            y = top + plot_height - bar_height
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-3:.1f}" height="{bar_height:.1f}" rx="2" fill="{colors[series_index % len(colors)]}"/>')
            parts.append(f'<title>{escape(category)} / {escape(name)}: {value:.4g}</title>')
            if intervals:
                low, high = intervals[series_index][category_index]
                cx = x + (bar_width - 3) / 2
                y_low = top + plot_height - plot_height * low / max_value
                y_high = top + plot_height - plot_height * high / max_value
                parts.append(f'<path d="M {cx:.1f},{y_high:.1f} V {y_low:.1f} M {cx-5:.1f},{y_high:.1f} H {cx+5:.1f} M {cx-5:.1f},{y_low:.1f} H {cx+5:.1f}" fill="none" stroke="#1c2835" stroke-width="1.3"/>')
        label_y = top + plot_height + 24
        lines = category.split("\n")
        parts.append(f'<text class="label" x="{center:.1f}" y="{label_y:.1f}" text-anchor="middle">')
        for line_index, line in enumerate(lines):
            parts.append(f'<tspan x="{center:.1f}" dy="{0 if line_index == 0 else 17}">{escape(line)}</tspan>')
        parts.append('</text>')
    legend_y = height - 28
    total_legend_width = len(series) * 175
    legend_x = max(left, (width - total_legend_width) / 2)
    for index, (name, _) in enumerate(series):
        x = legend_x + index * 175
        parts.append(f'<rect x="{x:.1f}" y="{legend_y-13}" width="14" height="14" fill="{colors[index % len(colors)]}"/>')
        parts.append(f'<text class="small" x="{x+20:.1f}" y="{legend_y}">{escape(name)}</text>')
    parts.append('</svg>')
    return "".join(parts)


def _write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _quartile_interval(row: dict[str, object]) -> tuple[float, float]:
    samples = [float(item) for item in str(row["time_samples_ms"]).split(";")]
    if len(samples) == 1:
        return samples[0], samples[0]
    q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return q1, q3


def _tree_trace_svg() -> str:
    tree = sample_tree()
    trace: list[dict[str, object]] = []
    alpha_beta_tree(tree, trace=trace)
    visited = {str(event["node"]) for event in trace}
    leaves: list[str] = []
    nodes: dict[str, tuple[TreeNode, int, float]] = {}

    def layout(node: TreeNode, name: str, depth: int) -> float:
        if node.value is not None:
            x = 75 + len(leaves) * 120
            leaves.append(name)
        else:
            x = statistics.mean(layout(child, f"{name}.{index}", depth + 1) for index, child in enumerate(node.children))
        nodes[name] = (node, depth, x)
        return x

    def exact_value(node: TreeNode, maximizing: bool) -> int:
        if node.value is not None:
            return node.value
        values = [exact_value(child, not maximizing) for child in node.children]
        return max(values) if maximizing else min(values)

    layout(tree, "root", 0)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="520" viewBox="0 0 1000 520">', '<rect width="100%" height="100%" fill="white"/>', '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#243447}</style>', '<text x="500" y="28" text-anchor="middle" font-size="21" font-weight="700">题目三：正序 Alpha-Beta 回传与剪枝</text>']
    for name, (node, depth, x) in nodes.items():
        for index, _ in enumerate(node.children):
            child_name = f"{name}.{index}"
            _, child_depth, child_x = nodes[child_name]
            pruned = child_name not in visited
            style = 'stroke="#b74646" stroke-dasharray="7,5"' if pruned else 'stroke="#8396a9"'
            parts.append(f'<line x1="{x}" y1="{90+depth*100}" x2="{child_x}" y2="{90+child_depth*100}" {style} stroke-width="2"/>')
    for name, (node, depth, x) in nodes.items():
        y = 90 + depth * 100
        pruned = name not in visited
        value = exact_value(node, depth % 2 == 0)
        label = str(value) if node.value is not None else ("MAX" if depth % 2 == 0 else "MIN") + f" = {value}"
        fill = "#fbe9e7" if pruned else "#e5eef8"
        parts.append(f'<rect x="{x-48}" y="{y-22}" width="96" height="44" rx="8" fill="{fill}" stroke="#6d859c"/>')
        parts.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="16">{label}</text>')
        if pruned:
            parts.append(f'<text x="{x}" y="{y+44}" text-anchor="middle" font-size="13" style="fill:#b74646">未访问</text>')
    parts.extend(['<text x="36" y="463" font-size="15">左侧第二个 MAX 读到 6 后：α=6 ≥ β=5，因此跳过其叶节点 9。</text>', '<text x="36" y="490" font-size="14">内部节点数值为完整 Minimax 真值；被剪枝节点的 Alpha-Beta 返回值可能只是界。</text>', '</svg>'])
    return "".join(parts)


def _grid_path_svg(
    grid: Grid,
    path: Sequence[Position],
    start: Position,
    goal: Position,
    title: str,
) -> str:
    cell = 48
    margin = 48
    rows = len(grid)
    cols = len(grid[0])
    width = margin * 2 + cols * cell
    height = margin * 2 + rows * cell + 35
    path_set = set(path)
    centers = [
        f"{margin + col * cell + cell / 2:.1f},{margin + row * cell + cell / 2:.1f}"
        for row, col in path
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#263748}</style>',
        f'<text x="{width/2:.1f}" y="26" text-anchor="middle" font-size="18" font-weight="700">{escape(title)}</text>',
    ]
    grid_labels: list[tuple[Position, str]] = []
    for row in range(rows):
        for col in range(cols):
            value = grid[row][col]
            position = (row, col)
            if value is None:
                fill = "#425466"
            elif position == start:
                fill = "#93d5ab"
            elif position == goal:
                fill = "#f4c27a"
            elif position in path_set:
                fill = "#c7dcf7"
            elif value == 0:
                fill = "#d8efe7"
            else:
                shade = max(0, min(9, value))
                fill = ("#ffffff" if shade <= 1 else
                        "#f0f3f6" if shade <= 3 else
                        "#e4eaf0" if shade <= 6 else "#d5dee8")
            x, y = margin + col * cell, margin + row * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#8794a1" stroke-width="1"/>')
            if position == start:
                label = "S"
            elif position == goal:
                label = "E"
            elif value is None:
                label = "X"
            else:
                label = str(value)
            text_color = "#ffffff" if value is None else "#263748"
            grid_labels.append((position, f'<text x="{x + cell/2:.1f}" y="{y + cell/2 + 5:.1f}" text-anchor="middle" font-size="15" font-weight="600" style="fill:{text_color}">{label}</text>'))
    if len(centers) > 1:
        parts.append(f'<polyline points="{" ".join(centers)}" fill="none" stroke="#1769aa" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" opacity="0.8"/>')
    parts.extend(label for position, label in grid_labels if position not in (start, goal))
    if len(centers) > 1:
        # Repaint endpoints so the route remains legible over them.
        for position, color, label in ((start, "#55a66b", "S"), (goal, "#e39a31", "E")):
            row, col = position
            cx, cy = margin + col * cell + cell / 2, margin + row * cell + cell / 2
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
            parts.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="14" font-weight="700" style="fill:#ffffff">{label}</text>')
    parts.append('</svg>')
    return "".join(parts)


def _html_table(rows: Sequence[dict[str, object]], columns: Sequence[tuple[str, str]]) -> str:
    if not rows:
        return "<p>无数据</p>"
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(key, '')))}</td>" for key, _ in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def build_dashboard(
    output: Path,
    astar_rows: Sequence[dict[str, object]],
    tree_rows: Sequence[dict[str, object]],
    game_rows: Sequence[dict[str, object]],
    distances: dict[str, dict[str, Optional[int]]],
    repeats: int,
    warmups: int,
) -> None:
    astar_cases = list(dict.fromkeys(str(row["case"]) for row in astar_rows))
    astar_series = []
    for heuristic in ("h=0", "安全启发"):
        values = [
            float(next(row["expanded"] for row in astar_rows if row["case"] == case and row["heuristic"] == heuristic))
            for case in astar_cases
        ]
        astar_series.append((heuristic, values))
    astar_time_series = []
    astar_time_intervals = []
    for heuristic in ("h=0", "安全启发"):
        matching_rows = [next(row for row in astar_rows if row["case"] == case and row["heuristic"] == heuristic) for case in astar_cases]
        values = [float(row["median_ms"]) for row in matching_rows]
        astar_time_series.append((heuristic, values))
        astar_time_intervals.append([_quartile_interval(row) for row in matching_rows])
    _write_svg(output / "astar_nodes.svg", _svg_bars("A*：不同地图的扩展节点数", astar_cases, astar_series, "扩展节点数"))
    _write_svg(output / "astar_runtime.svg", _svg_bars("A*：不同地图的中位耗时（误差线为 IQR）", astar_cases, astar_time_series, "中位耗时 / ms", intervals=astar_time_intervals))

    game_categories = ["H=2\nMinimax", "H=2\nAlpha-Beta", "H=4\nMinimax", "H=4\nAlpha-Beta"]
    orders = ("原顺序", "逆序", "即时净收益降序")
    game_node_series = []
    game_time_series = []
    game_time_intervals = []
    for order in orders:
        node_values = []
        time_values = []
        time_intervals = []
        for depth in (2, 2, 4, 4):
            algorithm = "Minimax" if len(node_values) % 2 == 0 else "Alpha-Beta"
            row = next(item for item in game_rows if item["depth"] == depth and item["algorithm"] == algorithm and item["order"] == order)
            node_values.append(float(row["calls"]))
            time_values.append(float(row["median_ms"]))
            time_intervals.append(_quartile_interval(row))
        game_node_series.append((order, node_values))
        game_time_series.append((order, time_values))
        game_time_intervals.append(time_intervals)
    _write_svg(output / "game_nodes.svg", _svg_bars("综合题：访问顺序对搜索节点的影响", game_categories, game_node_series, "递归调用数"))
    _write_svg(output / "game_runtime.svg", _svg_bars("综合题：搜索总耗时（误差线为 IQR）", game_categories, game_time_series, "中位耗时 / ms", intervals=game_time_intervals))

    tree_groups = [(case, order) for case in ("给定样例", "自设排序树") for order in ("正序", "逆序")]
    tree_categories = [f"{case}\n{order}" for case, order in tree_groups]
    tree_series = []
    for algorithm in ("Minimax", "Alpha-Beta"):
        tree_series.append((algorithm, [float(next(row["calls"] for row in tree_rows if row["case"] == case and row["algorithm"] == algorithm and row["order"] == order)) for case, order in tree_groups]))
    _write_svg(output / "tree_nodes.svg", _svg_bars("固定博弈树：访问顺序与节点数", tree_categories, tree_series, "递归调用数", width=760, height=440))

    distance_labels = list(LOCATIONS)
    distance_rows = [
        {"from": source, **{target: distances[source][target] for target in distance_labels}}
        for source in distance_labels
    ]
    sections = [
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>实验二搜索算法对照结果</title><style>body{font-family:'Microsoft YaHei',Arial,sans-serif;max-width:1200px;margin:32px auto;padding:0 18px;color:#243447;line-height:1.65}h1,h2{color:#17365d}img{max-width:100%;height:auto;border:1px solid #e4e9ef;border-radius:6px;margin:8px 0 24px}.table-wrap{overflow-x:auto;margin:12px 0 24px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d5dde6;padding:7px 9px;text-align:left;white-space:nowrap}th{background:#eef3f8}tr:nth-child(even){background:#fafbfd}.note{background:#f4f7fa;padding:12px 16px;border-left:4px solid #3672a5}</style>",
        "<h1>实验二：搜索算法对照实验</h1>",
        f"<p>计时口径：{repeats} 次正式运行，预热 {warmups} 次；绘图与文件写入不计入算法时间。A* 包含每次启发函数建表/扫描与输入检查；博弈搜索包含行动排序。距离矩阵预计算独立于博弈计时。随机种子：20261209。</p>",
        f"<p>运行环境：Python {platform.python_version()}；{html.escape(platform.platform())}；处理器：{html.escape(platform.processor() or '未提供')}。</p>",
        "<p class='note'>节点数下降不必然代表耗时下降。加权题的免费终点使用安全下界 m·max(D−1,0)；当 m=0 时启发函数退化为 0。</p>",
        "<h2>1. 样例路径</h2><img src='maze_sample_path.svg' alt='迷宫样例路径覆盖图'><img src='weighted_sample_path.svg' alt='加权地形样例路径覆盖图'>",
        "<h2>2. A* 启发函数对照</h2><img src='astar_nodes.svg' alt='不同地图的 A* 扩展节点数'><img src='astar_runtime.svg' alt='不同地图的 A* 中位耗时'>",
        _html_table(astar_rows, [("case", "地图"), ("heuristic", "启发函数"), ("cost", "最优代价"), ("path_steps", "路径步数"), ("expanded", "扩展节点"), ("generated", "生成节点"), ("heuristic_prepare_median_ms", "启发预处理 ms"), ("median_ms", "中位耗时 ms"), ("iqr_ms", "IQR ms")]),
        "<h2>3. 固定博弈树的访问顺序对照</h2><img src='tree_alpha_beta_trace.svg' alt='Alpha-Beta 界限更新和剪枝树图'><img src='tree_nodes.svg' alt='固定博弈树的节点访问对照'>",
        _html_table(tree_rows, [("case", "树"), ("algorithm", "算法"), ("order", "顺序"), ("value", "根值"), ("calls", "递归调用"), ("leaves", "叶节点"), ("pruned_children", "跳过分支"), ("median_ms", "中位耗时 ms")]),
        "<h2>4. 宝藏博弈：Minimax、Alpha-Beta 与行动排序</h2><img src='game_nodes.svg' alt='宝藏博弈节点数'><img src='game_runtime.svg' alt='宝藏博弈运行时间'>",
        _html_table(game_rows, [("depth", "H"), ("algorithm", "算法"), ("order", "访问顺序"), ("best_target", "首步"), ("best_value", "收益差"), ("calls", "递归调用"), ("leaves", "叶节点"), ("pruned_children", "跳过分支"), ("ordering_median_ms", "排序中位耗时 ms"), ("median_ms", "总中位耗时 ms"), ("iqr_ms", "总耗时 IQR ms")]),
        "<h3>各首步的精确收益与一种最优行动序列</h3>",
        _html_table([row for depth in (2, 4) for row in treasure_root_details(distances, depth)], [("depth", "H"), ("first_target", "固定首步"), ("immediate_gain_a", "A 首步净收益"), ("exact_value", "最优对抗收益差"), ("optimal_line", "一种最优行动序列")]),
        "<h2>5. A、B 与宝藏的两两最小移动费用</h2><p>进入费用依赖目标格，因此此表按有向起点→终点计算。</p>",
        _html_table(distance_rows, [("from", "起点 / 终点"), *((label, label) for label in distance_labels)]),
        "<h2>6. 结果解释建议</h2><ul><li>先确认不同方法返回相同的最优值，再比较搜索开销。</li><li>把节点减少与实际耗时分开解释；行动排序和更复杂的启发函数也有计算成本。</li><li>结合地图结构解释启发函数的紧致程度，不能只凭可采纳性断言它一定更快。</li><li>综合题需明确 H 表示行动层数，并逐步核对收益、位置、剩余宝藏和当前行动方。</li></ul>",
        "</html>",
    ]
    (output / "index.html").write_text("\n".join(sections), encoding="utf-8")


def run_experiments(output: Path, repeats: int, warmups: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    astar_rows = run_astar_benchmarks(repeats, warmups)
    tree_rows = run_tree_order_records(repeats, warmups)
    game_rows, distances = run_treasure_benchmarks(repeats, warmups)
    maze_result, weighted_result = sample_astar_results()
    _write_svg(
        output / "maze_sample_path.svg",
        _grid_path_svg(char_grid_to_costs(MAZE_SAMPLE), maze_result.path, (0, 0), (3, 4), "题目一：迷宫最短路径覆盖"),
    )
    _write_svg(
        output / "weighted_sample_path.svg",
        _grid_path_svg(char_grid_to_costs(WEIGHTED_SAMPLE, goal_free=True), weighted_result.path, (0, 0), (4, 4), "题目二：加权地形最小代价路径"),
    )
    write_csv(output / "astar_comparison.csv", astar_rows)
    write_csv(output / "tree_order_comparison.csv", tree_rows)
    write_csv(output / "treasure_game_comparison.csv", game_rows)
    write_csv(output / "treasure_root_details.csv", [row for depth in (2, 4) for row in treasure_root_details(distances, depth)])
    tree_trace: list[dict[str, object]] = []
    alpha_beta_tree(sample_tree(), trace=tree_trace)
    write_csv(output / "tree_pruning_trace.csv", tree_trace)
    _write_svg(output / "tree_alpha_beta_trace.svg", _tree_trace_svg())
    write_distance_csv(output / "treasure_distance_matrix.csv", distances)
    build_dashboard(output, astar_rows, tree_rows, game_rows, distances, repeats, warmups)
    metadata = {
        "python": platform.python_version(), "os": platform.platform(),
        "processor": platform.processor(), "seed": 20261209,
        "repeats": repeats, "warmups": warmups,
        "source_sha256": source_hashes(
            ALGORITHMS / "grid_search.py", ALGORITHMS / "question1.py", ALGORITHMS / "question2.py",
            ALGORITHMS / "question3.py", ALGORITHMS / "question4.py", Path(__file__),
        ),
        "neighbor_order": DIRECTIONS,
        "astar_tie_break": "(f, h, insertion_sequence)",
        "astar_timer_includes": "heuristic preparation, input validation, search, path reconstruction",
        "game_timer_includes": "move generation, ordering, recursive search, instrumentation",
        "game_timer_excludes": "distance-matrix preprocessing, output and visualization",
        "sorting_timer_scope": "order selection / reverse / sorted; excludes common legal-action generation",
        "metrics": {"expanded": "valid popped non-goal nodes expanded", "generated": "successful heap insertions, including start", "calls": "recursive calls including root and leaves", "pruned_children": "immediate child branches skipped, not all descendants"},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"实验结果已写入：{output.resolve()}")
    print(f"浏览器报告：{(output / 'index.html').resolve()}")
