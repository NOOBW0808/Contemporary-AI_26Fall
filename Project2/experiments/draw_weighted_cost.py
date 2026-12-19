"""从已存题目二地图/路径读取费用，绘制路径代价的累计过程。

运行：python -m experiments.draw_weighted_cost
仅用标准库，生成 SVG、CSV、JSON；PNG 可由浏览器导出。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from src.search import grid_search as lab
from experiments.draw_maze_process import COLORS, definitions, rect, text
from experiments._paths import REPRODUCED, RESULTS
from src.search.question2 import WEIGHTED_SAMPLE, weighted_safe_heuristic


def coordinate(point):
    return f"({point[0]},{point[1]})"


def read_stored_result():
    source = RESULTS / "base" / "weighted_sample_path.svg"
    root = ET.parse(source).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    polyline = root.find("s:polyline", ns)
    if polyline is None:
        raise ValueError("保存的题目二结果中未找到路径")

    def point_from_center(x, y):
        r, c = (y-72)/48, (x-72)/48
        if not r.is_integer() or not c.is_integer() or not (0 <= r < 5 and 0 <= c < 5):
            raise ValueError(f"无法解析保存的单元格坐标：{x}, {y}")
        return int(r), int(c)

    path = [point_from_center(*map(float, pair.split(","))) for pair in polyline.attrib["points"].split()]
    labels = {}
    for node in root.findall("s:text", ns):
        value = (node.text or "").strip()
        if value in ("S", "E") or value.isdigit():
            point = point_from_center(float(node.attrib["x"]), float(node.attrib["y"])-5)
            labels[point] = value
    if len(labels) != 25:
        raise ValueError("已有图中的地形标签不完整")
    stored_map = ["".join(labels[(r, c)] for c in range(5)) for r in range(5)]
    if stored_map != WEIGHTED_SAMPLE:
        raise ValueError("保存地图与当前代码的题目二地图不一致")
    grid = lab.char_grid_to_costs(stored_map, goal_free=True)
    start, goal = path[0], path[-1]
    if labels[start] != "S" or labels[goal] != "E":
        raise ValueError("路径端点与保存的 S/E 不一致")
    if any(lab.manhattan(a, b) != 1 for a, b in zip(path, path[1:])):
        raise ValueError("路径包含非法移动")
    total = 0
    rows = []
    for step, point in enumerate(path):
        r, c = point
        entry_cost = grid[r][c]
        added_cost = 0 if step == 0 else entry_cost
        if added_cost is None:
            raise ValueError("路径穿过障碍")
        total += added_cost
        rows.append({
            "step": step, "row": r, "col": c, "coordinate": coordinate(point),
            "terrain": labels[point], "entry_cost": entry_cost,
            "added_cost": added_cost, "cumulative_cost": total,
            "note": "起点初始值，不收费" if step == 0 else ("终点 E 免费" if point == goal else "进入普通格"),
        })
    checked = lab.astar(grid, start, goal, weighted_safe_heuristic(grid, goal))
    reference = lab.astar(grid, start, goal, lab.zero_heuristic)
    if checked.path != path or checked.cost != total or reference.cost != total:
        raise ValueError("保存路径/费用未通过 A* 与 h=0 核对")
    assert len(path) == 9 and total == 7 and rows[-1]["added_cost"] == 0
    metadata = {
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "grid": stored_map, "path": path, "moves": len(path)-1, "total_cost": total,
        "rule": "每步支付进入目的格的费用；初始起点不收费；E 的进入费用为 0",
        "start_initial_cost": 0, "goal_entry_cost": 0,
        "verification": {"saved_path_matches_astar": True, "cost_matches_h0": True},
    }
    return metadata, rows


def draw_map(metadata, rows):
    x, y, cell = 156, 329, 82
    path = [tuple(point) for point in metadata["path"]]
    step_at = {point: i for i, point in enumerate(path)}
    parts = []
    metrics = []
    for i in range(5):
        parts += [text(x+(i+.5)*cell, y-13, i, 15, COLORS["muted"], anchor="middle"),
                  text(x-18, y+i*cell+cell*.57, i, 15, COLORS["muted"], anchor="middle")]
    for r, row in enumerate(metadata["grid"]):
        for c, label in enumerate(row):
            point = r, c
            xx, yy = x+c*cell, y+r*cell
            fill = "#FFFFFF" if label not in ("3", "8") else ("#F7E8D5" if label == "3" else "#EBCDB3")
            if point in step_at:
                fill = COLORS["expanded"] if point != path[-1] else COLORS["green_bg"]
            parts.append(rect(xx+2, yy+2, cell-4, cell-4, fill, "#D5DFE9", 8))
            if point not in step_at:
                parts.append(text(xx+cell/2, yy+cell*.59, label, 26, "#7F5839" if label in ("3", "8") else "#91A1B0", anchor="middle", weight=600))
            else:
                step = step_at[point]
                caption = "g=0" if step == 0 else f"c={rows[step]['added_cost']}"
                metrics += [rect(xx+16, yy+53, cell-32, 19, fill, radius=4),
                            text(xx+cell/2, yy+68, caption, 15, COLORS["green"] if step == len(path)-1 else COLORS["muted"], anchor="middle")]
    centers = [(x+(c+.5)*cell, y+r*cell+29) for r, c in path]
    for i, ((ax, ay), (bx, by)) in enumerate(zip(centers, centers[1:]), start=1):
        color = COLORS["green"] if i == len(path)-1 else COLORS["blue"]
        parts.append(f'<path d="M{ax},{ay}L{bx},{by}" stroke="{color}" stroke-width="3.5" fill="none"/>')
        dx, dy = (bx-ax)/cell, (by-ay)/cell
        tx, ty = ax+(bx-ax)*.62, ay+(by-ay)*.62
        parts.append(f'<path d="M{tx-6*dx+4*dy},{ty-6*dy-4*dx}L{tx},{ty}L{tx-6*dx-4*dy},{ty-6*dy+4*dx}" stroke="{color}" stroke-width="2.3" fill="none"/>')
    parts.extend(metrics)
    for step, (r, c) in enumerate(path):
        xx, yy = x+c*cell, y+r*cell
        color = COLORS["green"] if step == len(path)-1 else COLORS["blue"]
        parts += [f'<circle cx="{xx+cell/2}" cy="{yy+29}" r="18" fill="{color}" stroke="white" stroke-width="2.5"/>',
                  text(xx+cell/2, yy+35, step, 20, "white", anchor="middle", weight=600)]
        if step in (0, len(path)-1):
            parts.append(text(xx+10, yy+19, "S" if step == 0 else "E", 13, color, weight=700))
    for xx, fill, label in ((104, "#FFFFFF", "费用 1"), (255, "#F7E8D5", "费用 3"), (406, "#EBCDB3", "费用 8")):
        parts += [rect(xx, 775, 21, 21, fill, "#D5DFE9", 4), text(xx+31, 792, label, 16, COLORS["muted"])]
    parts.append(text(88, 830, "圆内数字为路径步次 k；地形 3 和 8 均可通行。", 16, COLORS["muted"]))
    return "".join(parts)


def draw_cost_chart(rows):
    parts = []
    left, right, bottom, top = 774, 1510, 610, 330
    spacing = (right-left)/(len(rows)-1)
    scale = (bottom-top)/7
    positions = [(left+i*spacing, bottom-row["cumulative_cost"]*scale) for i, row in enumerate(rows)]
    parts.append(text(721, 312, "累计代价 gₖ", 16, COLORS["muted"]))
    for cost in range(8):
        yy = bottom-cost*scale
        parts += [f'<path d="M{left},{yy}H{right}" stroke="#E5ECF3" stroke-width="1"/>',
                  text(left-18, yy+5, cost, 15, COLORS["muted"], anchor="end")]
    area = f'M{left},{bottom} ' + " ".join(f'L{xx},{yy}' for xx, yy in positions) + f' L{right},{bottom}Z'
    parts.append(f'<path d="{area}" fill="#EAF1FD" opacity=".72"/>')
    for i, ((ax, ay), (bx, by)) in enumerate(zip(positions, positions[1:]), start=1):
        color = COLORS["green"] if i == len(rows)-1 else COLORS["blue"]
        parts.append(f'<path d="M{ax},{ay}L{bx},{by}" stroke="{color}" stroke-width="4" fill="none" stroke-linecap="round"/>')
    parts += [rect(1212, 291, 307, 28, COLORS["green_bg"], radius=7),
              text(1365, 311, "末步 +0：累计代价保持为 7", 15, COLORS["green"], anchor="middle", weight=600)]
    for i, (xx, yy) in enumerate(positions):
        color = COLORS["green"] if i == len(rows)-1 else COLORS["blue"]
        if i == len(rows)-1:
            parts.append(f'<circle cx="{xx}" cy="{yy}" r="12" fill="{COLORS["green_bg"]}"/>')
        parts += [f'<circle cx="{xx}" cy="{yy}" r="6.5" fill="{color}" stroke="white" stroke-width="2"/>',
                  text(xx, yy-17 if i < len(rows)-2 else yy+28, rows[i]["cumulative_cost"], 18, color, anchor="middle", weight=700),
                  text(xx, 646, i, 17, COLORS["ink"], anchor="middle", weight=600),
                  text(xx, 673, rows[i]["coordinate"], 14, COLORS["muted"], anchor="middle")]
    parts.append(text(1510, 696, "路径步次 k / 所在坐标", 13, COLORS["muted"], anchor="end"))
    parts += [rect(712, 714, 841, 114, "#F5F8FC", radius=10),
              text(729, 739, "本次增加的费用 Δgₖ", 15, COLORS["muted"])]
    baseline = 803
    for i, row in enumerate(rows):
        xx = left+i*spacing
        if i == 0:
            parts += [text(xx, 785, "—", 18, COLORS["muted"], anchor="middle"),
                      text(xx, 819, "初始", 13, COLORS["muted"], anchor="middle")]
        elif row["added_cost"]:
            parts += [rect(xx-15, baseline-36, 30, 36, "#9BBCEF", radius=4),
                      text(xx, baseline-44, f'+{row["added_cost"]}', 16, COLORS["blue"], anchor="middle", weight=600)]
        else:
            parts += [f'<path d="M{xx-18},{baseline}H{xx+18}" stroke="{COLORS["green"]}" stroke-width="4" stroke-linecap="round"/>',
                      text(xx, baseline-20, "+0", 18, COLORS["green"], anchor="middle", weight=700),
                      text(xx, baseline+16, "E 免费", 13, COLORS["green"], anchor="middle")]
    return "".join(parts)


def overview_svg(metadata, rows):
    width, height = 1640, 1180
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
             '<title id="title">题目二：加权地形路径代价的累计过程</title>',
             '<desc id="desc">左侧地图对应九个路径坐标，右侧折线展示累计费用从零逐次增加至七，末步进入免费终点后仍为七。下方列出费用和式。</desc>',
             definitions(), rect(0, 0, width, height, COLORS["paper"]),
             text(64, 50, "SEARCH ALGORITHMS  /  EXPERIMENT 02", 13, COLORS["muted"], weight=600),
             text(64, 105, "题目二  ·  路径代价的累计过程", 38, weight=700),
             text(64, 147, "按进入目的格计费：gₖ = gₖ₋₁ + c(vₖ)；起点不收费，终点 E 的进入费为 0。", 18, COLORS["muted"])]
    for x, value, label, color in ((1110, "8", "移动步数", COLORS["blue"]), (1268, "7", "总代价", COLORS["blue"]), (1426, "0", "终点进入费", COLORS["green"])):
        parts += [rect(x, 52, 140, 101, "white", "#E1E9F2", 12), text(x+18, 99, value, 32, color, weight=700), text(x+18, 132, label, 14, COLORS["muted"])]
    parts += [rect(64, 206, 600, 654, "white", "#DFE7F0", 16),
              text(88, 249, "A  ·  已保存的最小代价路径", 23, weight=600),
              text(88, 282, "按箭头行进；普通格支付进入费，E 免费。", 16, COLORS["muted"]),
              draw_map(metadata, rows),
              rect(688, 206, 888, 654, "white", "#DFE7F0", 16),
              text(712, 249, "B  ·  累计代价随路径步次的变化", 23, weight=600),
              text(712, 282, "折线表示累计 g；下方柱形表示该步新增费用。", 16, COLORS["muted"]),
              draw_cost_chart(rows),
              rect(64, 885, 1512, 225, "white", "#DFE7F0", 16),
              text(88, 926, "C  ·  逐步核算", 23, weight=600),
              text(88, 974, "总代价 = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 0 = 7", 30, COLORS["green"], weight=600),
              text(88, 1013, " → ".join(row["coordinate"] for row in rows), 18),
              rect(88, 1041, 1464, 42, "#EDF7F3", radius=8),
              text(105, 1069, "起点初始 g=0；前 7 次移动各 +1，最后进入 E 时 +0。因此移动 8 步，累计费用为 7。", 18, COLORS["green"]),
              text(64, 1151, "数据：已存 weighted_sample_path.svg 的地图和路径；逐格读取进入费，并与原 A* 和 h=0 的最优费用核对一致。", 14, COLORS["muted"]),
              '</svg>']
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPRODUCED / "weighted_cost")
    args = parser.parse_args()
    metadata, rows = read_stored_result()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "weighted_cost_accumulation.svg").write_text(overview_svg(metadata, rows), encoding="utf-8")
    (args.output / "weighted_cost_data.json").write_text(json.dumps({"metadata": metadata, "steps": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "weighted_cost_steps.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output": str(args.output.resolve()), "path": metadata["path"], "added_costs": [row["added_cost"] for row in rows[1:]], "cumulative_costs": [row["cumulative_cost"] for row in rows], "verified": metadata["verification"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
