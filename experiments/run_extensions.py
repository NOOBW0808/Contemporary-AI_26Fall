"""运行五种搜索优化变体的多轮配对对照，并输出 CSV/SVG/HTML。"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

from experiments._paths import ALGORITHMS, EXPERIMENTS, REPRODUCED, source_hashes
from experiments.search_experiments import median_iqr
from src.search.variants import (
    BASELINE_VARIANT, BASELINES, VARIANTS, VariantResult, extension_scenario, search_variant,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(format_cell(row.get(key, '')))}</td>" for key, _ in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def format_cell(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def dot_plot(
    title: str, labels: list[str], values: list[float], axis_label: str,
    *, intervals: list[tuple[float, float]] | None = None, log_axis: bool = False,
    selected_index: int | None = None, footer: str = "",
) -> str:
    """横向点图：长算法名完整显示，误差线与数值并列，对数轴保留小量级差异。"""
    width, left, right, top, row_height = 1120, 270, 200, 90, 52
    height = top + len(labels) * row_height + 85
    span = width - left - right
    low = min([*values, *(x[0] for x in intervals or [])])
    high = max([*values, *(x[1] for x in intervals or [])])
    if log_axis:
        minimum = 10 ** math.floor(math.log10(max(low, 1e-9)))
        maximum = 10 ** math.ceil(math.log10(max(high, minimum * 1.01)))
        ticks = [10 ** exponent for exponent in range(round(math.log10(minimum)), round(math.log10(maximum)) + 1)]
        def x(value: float) -> float:
            return left + span * math.log10(max(value, minimum) / minimum) / math.log10(maximum / minimum)
    else:
        minimum, maximum = 0.0, high * 1.1
        ticks = [maximum * index / 4 for index in range(5)]
        def x(value: float) -> float:
            return left + span * value / maximum
    esc = html.escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"Microsoft YaHei",Arial,sans-serif;fill:#243447;font-size:14px}</style>',
        f'<text x="30" y="34" style="font-size:21px;font-weight:700">{esc(title)}</text>',
        f'<text x="30" y="59" style="font-size:12px;fill:#617489">{esc(footer)}</text>',
    ]
    plot_bottom = top + len(labels) * row_height - 22
    for tick in ticks:
        xpos = x(tick)
        parts.append(f'<path d="M{xpos:.2f},{top-20}V{plot_bottom}" stroke="#e4e9ef"/>')
        parts.append(f'<text x="{xpos:.2f}" y="{plot_bottom+25}" text-anchor="middle">{tick:g}</text>')
    if minimum <= 1 <= maximum:
        parts.append(f'<path d="M{x(1):.2f},{top-20}V{plot_bottom}" stroke="#98a6b5" stroke-dasharray="5 4"/>')
    for index, (label, value) in enumerate(zip(labels, values)):
        y = top + index * row_height
        color = "#d26924" if index == selected_index else "#2877a8"
        if index == selected_index:
            parts.append(f'<rect x="18" y="{y-19}" width="{width-36}" height="37" rx="5" fill="#fff4e8"/>')
        parts.append(f'<text x="{left-18}" y="{y+5}" text-anchor="end">{esc(label)}</text>')
        if intervals:
            lo, hi = intervals[index]
            parts.append(f'<path d="M{x(lo):.2f},{y}H{x(hi):.2f} M{x(lo):.2f},{y-6}V{y+6} M{x(hi):.2f},{y-6}V{y+6}" stroke="{color}" stroke-width="2"/>')
            number = f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
        else:
            number = f"{value:,.0f}" if value >= 100 else f"{value:.3f}"
        parts.append(f'<circle cx="{x(value):.2f}" cy="{y}" r="5" fill="{color}"><title>{esc(label)}: {value}</title></circle>')
        parts.append(f'<text x="{width-right+17}" y="{y+5}" style="font-size:12px">{esc(number)}</text>')
    parts.append(f'<text x="{left+span/2}" y="{height-18}" text-anchor="middle">{esc(axis_label)}</text></svg>')
    return "".join(parts)


def write_snapshot(output: Path, rows: list[dict[str, object]], summary: list[dict[str, object]], batches: int, repeats: int, warmups: int) -> None:
    winner = next(row for row in summary if row["selected"])
    lines = [
        "# 创新拓展实测结果（脚本自动生成）", "",
        f"每场景 {batches} 批，每批 {warmups} 次预热、{repeats} 轮正式测量；共 {5*batches*repeats*7} 次正式搜索。",
        "每次搜索新建缓存；所有正式样本均核验最优值。计时含递归、排序、查表与统计，不含距离预计算和输出。", "",
        "| 算法 | 几何平均加速比 | 场景簇 Bootstrap 95% 区间 | 快于 Minimax 的配对比例 | 五场景调用数之和 | 入选 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(f"| {row['variant']} | {row['paired_geometric_speedup_vs_minimax']:.3f}× | {row['bootstrap_95ci_low']:.3f}–{row['bootstrap_95ci_high']:.3f}× | {row['paired_round_win_fraction']:.1%} | {row['sum_calls_across_scenarios']:,} | {'是' if row['selected'] else ''} |")
    lines += ["", f"按预设指标，选出 **{winner['variant']}**。此结果描述本机与这五个场景，重复运行可能改变相近候选的排名。",
              "置信区间按五个场景簇重采样，反映场景差异，不能视为对任意地图总体的严格推断。三个批次在同一进程、同一天完成，不代表跨机器复现。", "",
              "## 逐场景结果", "", "| 场景 | 算法 | 首步 / 最优值 | 调用数 | 缓存命中 | PVS 重搜 | 中位 ms | IQR ms |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['scenario']} | {row['variant']} | {row['best_target']} / {row['best_value']} | {row['calls']:,} | {row['tt_hits']} | {row['pvs_researches']} | {row['median_ms']:.4f} | {row['iqr_ms']:.4f} |")
    lines += ["", "调用数为每场景一次搜索的确定性计数，五场景之和不乘重复轮数；叶节点与缓存命中仍计入调用数。", "",
              "原始逐轮记录见 `raw_rounds.csv`（纳秒、批次、轮次、执行次序）；场景汇总见 `variant_rounds.csv`；综合排名见 `variant_summary.csv`；分批排名见 `batch_summary.csv`。", ""]
    (output / "实测结果.md").write_text("\n".join(lines), encoding="utf-8")


def run_variant_tournament(
    repeats: int, warmups: int, batches: int = 3,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """多场景随机轮转重复对比；计时样本按 scenario × round 配对。"""
    if repeats < 3 or warmups < 0 or batches < 1:
        raise ValueError("use at least three measured rounds, non-negative warmups and at least one batch")
    case_specs = ((4, 4), (6, 4), (6, 6), (8, 6), (8, 8))
    rows: list[dict[str, object]] = []
    raw_rounds: list[dict[str, object]] = []
    variants = [*BASELINES, *VARIANTS]
    for treasure_count, depth in case_specs:
        names, values, distances = extension_scenario(treasure_count)
        measured_by_variant: dict[str, list[float]] = {name: [] for name in variants}
        ordering_by_variant: dict[str, list[float]] = {name: [] for name in variants}
        final_results: dict[str, VariantResult] = {}
        expected_value = search_variant(names, values, distances, depth, BASELINE_VARIANT).best_value
        for batch in range(1, batches + 1):
            for variant_name in variants:
                for _ in range(warmups):
                    search_variant(names, values, distances, depth, variant_name)
            random_order = random.Random(20261209 + treasure_count * 100 + depth + batch * 10000)
            for round_index in range(1, repeats + 1):
                round_order = list(variants)
                random_order.shuffle(round_order)
                for execution_order, variant_name in enumerate(round_order, start=1):
                    started = time.perf_counter_ns()
                    measured = search_variant(names, values, distances, depth, variant_name)
                    elapsed_ns = time.perf_counter_ns() - started
                    if measured.best_value != expected_value:
                        raise AssertionError(f"value mismatch: {treasure_count=}, {depth=}, {variant_name=}")
                    measured_by_variant[variant_name].append(elapsed_ns / 1_000_000)
                    ordering_by_variant[variant_name].append(measured.stats.ordering_ns / 1_000_000)
                    final_results[variant_name] = measured
                    raw_rounds.append({
                        "scenario": f"{treasure_count}宝藏/H={depth}",
                        "batch": batch, "round": round_index,
                        "execution_order": execution_order, "variant": variant_name,
                        "elapsed_ns": elapsed_ns, "elapsed_ms": elapsed_ns / 1_000_000,
                        "ordering_ns": measured.stats.ordering_ns,
                        "best_target": measured.best_target, "best_value": measured.best_value,
                        "calls": measured.stats.calls, "leaves": measured.stats.leaves,
                        "tt_hits": measured.stats.tt_hits, "tt_stores": measured.stats.tt_stores,
                        "pvs_researches": measured.stats.pvs_researches,
                        "matches_minimax": True,
                    })
        for variant_name in variants:
            measured = final_results[variant_name]
            timings = measured_by_variant[variant_name]
            median_ms, iqr_ms = median_iqr(timings)
            ordering_median_ms, ordering_iqr_ms = median_iqr(ordering_by_variant[variant_name])
            rows.append({
                "scenario": f"{treasure_count}宝藏/H={depth}",
                "treasure_count": treasure_count,
                "depth": depth,
                "variant": variant_name,
                "best_target": measured.best_target,
                "best_value": measured.best_value,
                "calls": measured.stats.calls,
                "leaves": measured.stats.leaves,
                "pruned_children": measured.stats.pruned_children,
                "tt_lookups": measured.stats.tt_lookups,
                "tt_hits": measured.stats.tt_hits,
                "tt_stores": measured.stats.tt_stores,
                "pvs_researches": measured.stats.pvs_researches,
                "ordering_median_ms": ordering_median_ms,
                "ordering_iqr_ms": ordering_iqr_ms,
                "median_ms": median_ms,
                "iqr_ms": iqr_ms,
                "time_samples_ms": ";".join(str(sample) for sample in timings),
            })

    baseline_rows = {str(row["scenario"]): row for row in rows if row["variant"] == BASELINE_VARIANT}
    paired_speedups: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        scenario = str(row["scenario"])
        baseline_samples = [float(item) for item in str(baseline_rows[scenario]["time_samples_ms"]).split(";")]
        variant_samples = [float(item) for item in str(row["time_samples_ms"]).split(";")]
        paired_speedups.setdefault(str(row["variant"]), {})[scenario] = [
            base / max(candidate, 1e-12) for base, candidate in zip(baseline_samples, variant_samples)
        ]

    def cluster_bootstrap_ci(per_scenario: dict[str, list[float]], repetitions: int = 1000) -> tuple[float, float]:
        rng = random.Random(42017)
        scenario_names = sorted(per_scenario)
        estimates = []
        for _ in range(repetitions):
            sampled_scenarios = [rng.choice(scenario_names) for _ in scenario_names]
            values = [ratio for scenario in sampled_scenarios for ratio in per_scenario[scenario]]
            estimates.append(math.exp(statistics.mean(math.log(max(ratio, 1e-12)) for ratio in values)))
        estimates.sort()
        return estimates[int(0.025 * repetitions)], estimates[min(repetitions - 1, int(0.975 * repetitions))]

    aggregate: list[dict[str, object]] = []
    for variant_name in variants:
        variant_rows = [row for row in rows if row["variant"] == variant_name]
        per_scenario = paired_speedups[variant_name]
        speedups = [ratio for ratios in per_scenario.values() for ratio in ratios]
        geometric_speedup = math.exp(statistics.mean(math.log(max(value, 1e-12)) for value in speedups))
        ci_low, ci_high = cluster_bootstrap_ci(per_scenario)
        aggregate.append({
            "variant": variant_name,
            "paired_geometric_speedup_vs_minimax": geometric_speedup,
            "bootstrap_95ci_low": ci_low,
            "bootstrap_95ci_high": ci_high,
            "paired_round_win_fraction": sum(value > 1 for value in speedups) / len(speedups),
            "median_calls_across_scenarios": statistics.median(int(row["calls"]) for row in variant_rows),
            "sum_calls_across_scenarios": sum(int(row["calls"]) for row in variant_rows),
            "scenarios_correct": len(variant_rows),
            "all_values_match_minimax": all(int(row["best_value"]) == int(next(base["best_value"] for base in rows if base["scenario"] == row["scenario"] and base["variant"] == BASELINE_VARIANT)) for row in variant_rows),
        })
    aggregate.sort(key=lambda row: (-float(row["paired_geometric_speedup_vs_minimax"]), int(row["sum_calls_across_scenarios"])))
    winner = next(str(row["variant"]) for row in aggregate
                  if row["variant"] in VARIANTS and row["all_values_match_minimax"])
    for row in aggregate:
        row["selected"] = row["variant"] == winner
        row["selection_rule"] = "五个候选中，五场景×批次×配对轮次耗时加速比几何平均最高；每次结果必须与 Minimax 同值"
    return rows, aggregate, raw_rounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=25, help="正式配对轮数，至少 3")
    parser.add_argument("--warmups", type=int, default=3, help="每个场景/算法的预热次数")
    parser.add_argument("--batches", type=int, default=3, help="独立预热和轮转的测量批次数")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "extensions")
    args = parser.parse_args()
    if args.repeats < 3 or args.warmups < 0 or args.batches < 1:
        parser.error("--repeats 至少为 3，--warmups 不能为负数，--batches 至少为 1")

    args.output.mkdir(parents=True, exist_ok=True)
    rows, summary, raw_rounds = run_variant_tournament(args.repeats, args.warmups, args.batches)
    if not all(bool(row["all_values_match_minimax"]) for row in summary):
        raise SystemExit("正确性门槛未通过：至少一个变体与 Minimax 的收益差不一致")

    write_csv(args.output / "variant_rounds.csv", rows)
    write_csv(args.output / "variant_summary.csv", summary)
    write_csv(args.output / "raw_rounds.csv", raw_rounds)
    winner = next(str(row["variant"]) for row in summary if row["selected"])
    batch_rows = []
    baseline_times = {(row['scenario'], row['batch'], row['round']): row['elapsed_ns'] for row in raw_rounds if row['variant'] == 'Minimax'}
    for batch in range(1, args.batches + 1):
        scores = []
        for variant in [*BASELINES, *VARIANTS]:
            samples = [row for row in raw_rounds if row['batch'] == batch and row['variant'] == variant]
            score = math.exp(statistics.mean(math.log(baseline_times[(row['scenario'], batch, row['round'])] / row['elapsed_ns']) for row in samples))
            scores.append({'batch': batch, 'variant': variant, 'geometric_speedup': score})
        batch_winner = max((row for row in scores if row['variant'] in VARIANTS), key=lambda row: row['geometric_speedup'])['variant']
        for row in sorted(scores, key=lambda row: -row['geometric_speedup']):
            row['selected_in_batch'] = row['variant'] == batch_winner
            batch_rows.append(row)
    write_csv(args.output / "batch_summary.csv", batch_rows)
    run_metadata = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "warmups_per_algorithm_per_scenario": args.warmups,
        "paired_rounds_per_scenario": args.repeats,
        "batches": args.batches,
        "total_measured_searches": len(raw_rounds),
        "round_seed_formula": "20261209 + treasure_count * 100 + depth + batch * 10000 (batch starts at 1)",
        "timer_includes": "move generation, sorting, recursive search, fresh TT maintenance and instrumentation",
        "timer_excludes": "distance precomputation, CSV, plotting, reporting",
        "source_sha256": source_hashes(
            ALGORITHMS / "grid_search.py", ALGORITHMS / "question4.py",
            ALGORITHMS / "variants.py", EXPERIMENTS / "search_experiments.py", Path(__file__),
        ),
        "scenarios": ["4宝藏/H=4", "6宝藏/H=4", "6宝藏/H=6", "8宝藏/H=6", "8宝藏/H=8"],
        "variant_definitions": {"baselines": list(BASELINES), "optimization_variants": list(VARIANTS)},
        "selection_rule": "all values must match Minimax, then maximize the geometric mean of paired per-round speedups across all scenario-round pairs",
        "bootstrap": "95% percentile interval, resampling scenario clusters; 1000 replicates",
        "selected_variant": winner,
    }
    (args.output / "metadata.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "selected_config.json").write_text(json.dumps({"variant": winner, "selection_metric": "paired geometric mean speedup", "results": "variant_summary.csv"}, ensure_ascii=False, indent=2), encoding="utf-8")
    write_snapshot(args.output, rows, summary, args.batches, args.repeats, args.warmups)

    names = [str(row["variant"]) for row in summary]
    speedup_values = [float(row["paired_geometric_speedup_vs_minimax"]) for row in summary]
    call_values = [float(row["sum_calls_across_scenarios"]) for row in summary]
    selected_index = names.index(winner)
    footer = f"5 个固定场景；{args.batches} 批 × {args.repeats} 轮；每批每场景预热 {args.warmups} 次；橙色为本次入选变体"
    (args.output / "variant_speedup.svg").write_text(dot_plot("搜索变体：相对 Minimax 的配对几何平均加速比", names, speedup_values, "加速比（对数轴，大于 1 表示更快）", intervals=[(float(row['bootstrap_95ci_low']), float(row['bootstrap_95ci_high'])) for row in summary], log_axis=True, selected_index=selected_index, footer=footer + "；线段为 95% 场景簇 Bootstrap 区间"), encoding="utf-8")
    (args.output / "variant_nodes.svg").write_text(dot_plot("搜索变体：五场景递归调用数之和", names, call_values, "调用次数（对数轴，越少越好；每场景一次搜索，含叶节点和缓存命中）", log_axis=True, selected_index=selected_index, footer=footer), encoding="utf-8")
    runtime_images = []
    for index, scenario in enumerate(run_metadata['scenarios'], start=1):
        scene_rows = [next(row for row in rows if row['scenario'] == scenario and row['variant'] == name) for name in names]
        intervals = []
        for row in scene_rows:
            q1, _, q3 = statistics.quantiles([float(item) for item in str(row['time_samples_ms']).split(';')], method='inclusive')
            intervals.append((q1, q3))
        filename = f"runtime_case_{index}.svg"
        (args.output / filename).write_text(dot_plot(f"{scenario}：搜索总耗时", names, [float(row['median_ms']) for row in scene_rows], "搜索时间 / ms（对数轴；点为中位数，线段为 Q1–Q3）", intervals=intervals, log_axis=True, selected_index=selected_index, footer=footer), encoding='utf-8')
        runtime_images.append(f"<img src='{filename}' alt='{scenario} 中位耗时与四分位区间'>")

    css = "body{font-family:'Microsoft YaHei',Arial,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#243447;line-height:1.7}h1,h2{color:#17365d}img{max-width:100%;border:1px solid #e4e9ef;margin:10px 0 24px}.table{overflow-x:auto;margin:12px 0 26px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d5dde6;padding:8px;white-space:nowrap;text-align:left}th{background:#eef3f8}tr:nth-child(even){background:#fafbfd}.callout{background:#f4f7fa;border-left:4px solid #3672a5;padding:12px 18px}"
    page = [
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>实验二创新与拓展：{html.escape(winner)}</title><style>{css}</style>",
        "<h1>实验二：搜索优化变体的多轮对照</h1>",
        f"<p>运行环境：Python {platform.python_version()}；{html.escape(platform.platform())}；处理器：{html.escape(platform.processor() or '未提供')}。共 {args.batches} 批，每批每个场景先预热 {args.warmups} 次，再进行 {args.repeats} 轮随机轮转配对测量。</p>",
        f"<p class='callout'>选出的变体：<b>{html.escape(winner)}</b>。正确性门槛：所有场景都必须与 Minimax 返回相同最优收益；选择指标：五场景×轮次的配对耗时加速比几何平均。95% 区间按场景簇进行百分位 Bootstrap（1000 次）。</p>",
        "<h2>综合性能</h2><img src='variant_speedup.svg' alt='相对 Minimax 的加速比'><img src='variant_nodes.svg' alt='累计搜索节点'>",
        table(summary, [("variant", "算法/变体"), ("paired_geometric_speedup_vs_minimax", "配对几何平均加速"), ("bootstrap_95ci_low", "95% CI 下界"), ("bootstrap_95ci_high", "95% CI 上界"), ("paired_round_win_fraction", "更快样本比例"), ("sum_calls_across_scenarios", "累计节点调用"), ("all_values_match_minimax", "同值校验"), ("selected", "入选")]),
        "<p>仅五个固定场景，区间描述场景差异；相近候选排名不等于普遍显著优越。计时包含搜索统计；三批在同一进程完成。所有图均可单独打开 SVG，用于报告插图。</p>",
        "<h2>分批排名</h2>",
        table(batch_rows, [('batch', '批次'), ('variant', '变体'), ('geometric_speedup', '几何平均加速'), ('selected_in_batch', '批内入选')]),
        "<h2>各场景的耗时分布</h2>", *runtime_images,
        "<h2>各场景指标</h2>",
        table(rows, [("scenario", "场景"), ("variant", "变体"), ("best_target", "首步"), ("best_value", "最优收益差"), ("calls", "节点调用"), ("leaves", "叶节点"), ("pruned_children", "剪除分支"), ("tt_hits", "缓存命中"), ("tt_stores", "缓存写入"), ("pvs_researches", "PVS 重搜"), ("ordering_median_ms", "排序中位耗时 ms"), ("ordering_iqr_ms", "排序 IQR ms"), ("median_ms", "中位总耗时 ms"), ("iqr_ms", "总耗时 IQR ms")]),
        "<p>逐轮明细见 <a href='raw_rounds.csv'>raw_rounds.csv</a>；场景汇总见 <a href='variant_rounds.csv'>variant_rounds.csv</a>；跨场景排名见 <a href='variant_summary.csv'>variant_summary.csv</a>；运行参数见 <a href='metadata.json'>metadata.json</a>。</p>",
        "</html>",
    ]
    (args.output / "index.html").write_text("\n".join(page), encoding="utf-8")
    print(f"胜出变体：{winner}")
    print(f"汇总：{(args.output / 'variant_summary.csv').resolve()}")
    print(f"浏览器报告：{(args.output / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
