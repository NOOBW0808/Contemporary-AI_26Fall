"""从逐轮记录核查汇总表，绘制复测、缓存消融与价值扫描图，不重新计时。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import geometric_mean, median

from experiments._paths import REPRODUCED, RESULTS
from experiments.run_followup import GREEDY, SELECTED, save


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def game_summary(folder, study, repeats):
    times = defaultdict(dict)
    for r in read(folder, study + "_raw"):
        key = (r["depth"], r["method"], r["seed"])
        samples = times[key]
        if r["round"] in samples:
            raise ValueError("duplicate round")
        samples[r["round"]] = r

    base = GREEDY if study == "heldout" else "off"
    groups = defaultdict(list)
    for row in read(folder, study):
        h, method, seed = row["depth"], row["method"], row["seed"]
        samples = times[h, method, seed]
        reference = times[h, base, seed]
        assert len(samples) == repeats
        assert all(r["target"] in row["optimal_moves"].split("|") and r["value"] == row["value"]
                   and r["calls"] == row["calls"] for r in samples.values())
        assert median(int(r["ns"]) for r in samples.values()) / 1e6 == float(row["median_ms"])
        ratio = geometric_mean(int(reference[i]["ns"]) / int(r["ns"]) for i, r in samples.items())
        assert math.isclose(ratio, float(row["paired_speedup"]))
        groups[h, method].append(row)

    summary = {}
    for (h, method), rows in groups.items():
        assert len({r["seed"] for r in rows}) == len(rows) == 12
        summary.setdefault(h, {})[method] = dict(
            speedup=geometric_mean(float(r["paired_speedup"]) for r in rows),
            faster_maps=sum(float(r["paired_speedup"]) > 1 for r in rows),
            ms=median(float(r["median_ms"]) for r in rows),
            **{k: median(int(r[k]) for r in rows) for k in
               ("calls", "tt_hits", "exact_hits", "lower_hits", "upper_hits", "bound_cutoffs")})
    if study == "heldout":
        for h, stats in summary.items():
            trial = groups[h, SELECTED]
            baseline = {r["seed"]: float(r["median_ms"]) for r in groups[h, GREEDY]}
            stats[SELECTED]["median_wins"] = sum(
                float(r["median_ms"]) < baseline[r["seed"]] for r in trial)
            # 分层重采样，保留每类 4 张图的配比。同一布局的 11 轮始终一起取。
            rng = random.Random(42017)
            strata = [[float(r["paired_speedup"]) for r in trial if r["kind"] == k]
                      for k in ("open", "walls", "weighted")]
            samples = sorted(geometric_mean(rng.choice(group) for group in strata for _ in group)
                             for _ in range(5000))
            stats[SELECTED]["map_interval"] = [samples[125], samples[4875]]
    return summary


def path_summary(folder, repeats):
    times = defaultdict(list)
    for r in read(folder, "paths_raw"):
        times[r["count"], r["seed"], r["method"]].append(int(r["ns"]))
    assert all(len(v) == repeats for v in times.values())
    result = {}
    for count in ("1", "4", "16", "32"):
        seeds = sorted({s for n, s, m in times if n == count})
        assert len(seeds) == 12
        a, b = [[median(times[count, s, m])/1e6 for s in seeds] for m in ("astar", "reverse")]
        result[count] = dict(astar_ms=median(a), reverse_ms=median(b),
                             reverse_wins=sum(x > y for x, y in zip(a, b)))
    return result


BLUE, ORANGE, INK, GRAY = "#186393", "#bf541f", "#1a3549", "#506678"


class Figure:
    def __init__(self, height):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
                      '<rect width="100%" height="100%" fill="white"/>',
                      '<style>text{font-family:"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>']

    def label(self, x, y, text, color=INK, anchor="middle", size=18):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{text}</text>')

    def line(self, x, y, xx, yy, color="#dae3ea", width=1.5):
        self.items.append(f'<path d="M{x},{y} L{xx},{yy}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, color, radius=5):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    def write(self, file):
        file.write_text("\n".join([*self.items, "</svg>"]), encoding="utf-8")


def layouts(folder):
    rows = [r for r in read(folder, "heldout") if r["method"] == SELECTED]
    fig = Figure(300)
    colors = {"open": BLUE, "walls": ORANGE, "weighted": "#178173"}
    for i, (k, name) in enumerate(zip(colors, ("开放", "隔墙", "加权"))):
        fig.dot(110+120*i, 25, colors[k], 6)
        fig.label(128+120*i, 31, name, anchor="start")
    fig.label(930, 31, "纯排序耗时 / 排序加表耗时", GRAY, "end")
    maximum = max(1.5, max(float(r["paired_speedup"]) for r in rows))
    limit = math.ceil(maximum*10)/10
    low = min(0.7, math.floor(min(float(r["paired_speedup"]) for r in rows)*10)/10)
    def x(v):
        return 110 + 815*(v-low)/(limit-low)
    for i in range(round(low*10), round(limit*10)+1):
        v = i/10
        fig.line(x(v), 48, x(v), 247, GRAY if v == 1 else "#e2e8ef")
        fig.label(x(v), 276, f"{v:g}×", GRAY, size=16)
    for i, depth in enumerate(("4", "6", "8")):
        y = 81 + i*65
        fig.label(76, y+6, f"H={depth}", anchor="end")
        used = []
        for r in sorted((r for r in rows if r["depth"] == depth), key=lambda r: float(r["paired_speedup"])):
            px = x(float(r["paired_speedup"]))
            offset = next(d for j in range(13) for d in (j*10, -j*10)
                          if all(abs(px-other) >= 10 or d != delta for other, delta in used))
            used.append((px, offset))
            fig.dot(px, y+offset, colors[r["kind"]], 4.7)
    fig.write(folder/"heldout.svg")


def ablation(folder, report):
    fig = Figure(315)
    fig.label(30, 30, "八宝藏完整搜索", anchor="start", size=21)
    fig.label(355, 30, "调用次数", BLUE, size=19)
    fig.label(790, 30, "搜索中位耗时 / ms", ORANGE, size=19)
    data = report["ablation"]["8"]
    for i, (key, name) in enumerate(zip(("off", "write_only", "exact", "bounds", "all"),
                                        ("无表", "禁用命中", "仅精确值", "仅上下界", "全部类型"))):
        y = 76+49*i
        fig.label(153, y+6, name, anchor="end")
        for left, field, color, digits in ((185, "calls", BLUE, 1), (604, "ms", ORANGE, 3)):
            val = data[key][field]
            right = left + 265*val/max(r[field] for r in data.values())
            fig.line(left, y, right, y, color, 15)
            fig.label(right+12, y+6, f"{val:,.{digits}f}", color, "start")
    fig.write(folder/"ablation.svg")


def sweep(folder):
    fig = Figure(365)
    rows = read(folder, "t3_sweep")
    for i, h in enumerate(("2", "4")):
        left = 78 + i*487
        fig.label(left, 31, f"H={h}   固定首步后的分差 U", anchor="start", size=20)
        def x(v):
            return left + 19*v
        def y(u):
            return 175 - 7*u
        for u in (-16, -8, 0, 8, 16):
            fig.line(left, y(u), x(20), y(u), GRAY if u == 0 else "#e2e8ef")
            fig.label(left-10, y(u)+6, u, GRAY, "end", 16)
        for v in (0, 3, 6, 8, 12, 16, 20):
            fig.label(x(v), 314, v, GRAY, size=16)
        fig.label(x(10), 347, "T3 价值")
        for j, (field, color) in enumerate((("U_T2", BLUE), ("U_T3", ORANGE))):
            fig.label(left+295+65*j, 30, field[2:], color)
            pts = [(x(int(r["T3"])), y(int(r[field]))) for r in rows if r["depth"] == h]
            for a, b in zip(pts, pts[1:]):
                fig.line(*a, *b, color, 2.5)
            for px, py in pts:
                fig.dot(px, py, color, 3.8)
    fig.write(folder/"sweep.svg")


def verify_values(grid, sweep_rows):
    """直接从原题距离矩阵计算整条行动序列的得分，独立核对两张扫描表。"""
    matrix = read(RESULTS / "base", "treasure_distance_matrix")
    names = ("T1", "T2", "T3", "T4")
    distance = {r["from/to"]: {t: int(r[t]) for t in names} for r in matrix}
    expected = {(*vs, 4) for vs in product(range(1, 13), repeat=4)}
    for rows, cases in ((grid, expected), (sweep_rows, {(9, 6, v, 7, h) for v in range(21) for h in (2, 4)})):
        for row in rows:
            values = {t: int(row[t]) for t in names}
            depth = int(row["depth"])
            cases.remove((*values.values(), depth))  # 重复或越界的输入会直接报错
            leaves = {}
            for moves in permutations(names, depth):
                origins = ("A", "B") + moves
                leaves[moves] = sum((-1)**i * (values[t] - distance[origins[i]][t])
                                    for i, t in enumerate(moves))

            # 在完整对局分差上剪枝，窗口无需平移。计数包括根节点。
            def replay(prefix, alpha, beta, ordered):
                if len(prefix) == depth:
                    return leaves[prefix], 1
                moves = [t for t in names if t not in prefix]
                if ordered:
                    pos = (("A", "B") + prefix)[-2]
                    moves.sort(key=lambda t: distance[pos][t] - values[t])
                maximizing = len(prefix) % 2 == 0
                best, calls = (-math.inf if maximizing else math.inf), 1
                for t in moves:
                    score, count = replay(prefix + (t,), alpha, beta, ordered)
                    calls += count
                    if maximizing:
                        best = max(best, score)
                        alpha = max(alpha, best)
                    else:
                        best = min(best, score)
                        beta = min(beta, best)
                    if alpha >= beta:
                        break
                return best, calls

            for ordered, field in ((False, "original_calls"), (True, "sorted_calls")):
                result = replay((), -math.inf, math.inf, ordered)
                if result != (int(row["value"]), int(row[field])):
                    raise ValueError((field, row, result))
            scores = leaves
            for length in range(depth - 1, 0, -1):
                choose = min if length % 2 else max
                scores = {p: choose(scores[p + (t,)] for t in names if t not in p)
                          for p in permutations(names, length)}
            best = max(scores.values())
            optimal = "|".join(t for t in names if scores[t,] == best)
            if (any(scores[t,] != int(row["U_" + t]) for t in names)
                    or optimal != row["optimal"] or best != int(row["value"])
                    or int(row["delta"]) != int(row["sorted_calls"]) - int(row["original_calls"])):
                raise ValueError(("incorrect value scan", row))
        if cases:
            raise ValueError(f"{len(cases)} missing value combinations")


def summarize(folder):
    repeats = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))["repeats"]
    report = {key: game_summary(folder, key, repeats) for key in ("heldout", "ablation")}
    report["paths"] = path_summary(folder, repeats)
    grid = read(folder, "value_grid")
    verify_values(grid, read(folder, "t3_sweep"))
    report["heldout_speedup"] = {
        method: geometric_mean(depth[method]["speedup"] for depth in report["heldout"].values())
        for method in report["heldout"]["4"]
    }
    changes = [int(r["sorted_calls"]) - int(r["original_calls"]) for r in grid]
    report["ordering"] = dict(fewer=sum(d < 0 for d in changes), equal=changes.count(0),
                              more=sum(d > 0 for d in changes), max_delta=max(changes))
    case = json.loads((folder/"counterexample.json").read_text(encoding="utf-8"))
    assert all(case[k] == v for k, v in report["ordering"].items())
    save(folder/"summary.json", report)
    layouts(folder)
    ablation(folder, report)
    sweep(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPRODUCED/"followup")
    summarize(parser.parse_args().input)
