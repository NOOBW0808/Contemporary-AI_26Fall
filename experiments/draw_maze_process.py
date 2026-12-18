"""重放已有 A*，核对已存路径，输出题目一的搜索过程图与逐步数据。

运行：python -m experiments.draw_maze_process
PNG 可由浏览器对生成的 SVG 截图导出；交付目录已包含高分辨率 PNG。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import inspect
import json
import sys
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

from src.search import grid_search as lab
from src.search.question1 import MAZE_SAMPLE
from experiments._paths import REPRODUCED, RESULTS


COLORS = {
    "ink": "#19354B", "muted": "#60778B", "paper": "#F3F6FA",
    "grid": "#D9E2EC", "wall": "#42556A", "open": "#D9F2ED",
    "open_ink": "#1D7369", "expanded": "#DFEAFB", "blue": "#316BC5",
    "current": "#E9953B", "current_bg": "#FFF0DC", "green": "#12856B",
    "green_bg": "#DDF3E9", "white": "#FFFFFF",
}
HEADINGS = [
    ("初始化候选集", "将起点 S 加入 Open，g=0，h=7。"),
    ("扩展起点 S", "右、下两格代价相同，右格先入队。"),
    ("向右推进", "选择 (0,1)，发现右侧的 (0,2)。"),
    ("遇障碍后向下", "(0,3) 为墙，转向可通行的 (1,2)。"),
    ("比较两个新候选", "两者 f、h 相同，(1,3) 先入队。"),
    ("进入右侧通道", "选择 (1,3)，继续发现 (1,4)。"),
    ("沿目标列向下", "(2,4) 的 f=7，优于 (0,4) 的 f=9。"),
    ("发现终点 E", "E 加入 Open；此时尚未结束搜索。"),
    ("终点出队，回溯成路", "E 被取出后，沿父节点回溯得到最短路。"),
]


def coord(point) -> str:
    return f"({point[0]},{point[1]})"


def record_search() -> tuple[dict, list[dict]]:
    """用行跟踪记录原函数的运行状态，避免另写一套 A* 来模拟。"""
    grid = lab.char_grid_to_costs(MAZE_SAMPLE)
    start, goal = (0, 0), (3, 4)
    # astar 校验输入，搜索循环和状态由 _astar_search 维护。
    search = lab._astar_search
    lines, first_line = inspect.getsourcelines(search)
    loop_offset = next((i for i, line in enumerate(lines) if line.strip() == "while frontier:"), None)
    if loop_offset is None:
        raise RuntimeError("无法定位 A* 搜索循环，请更新迷宫重放脚本的跟踪位置")
    loop_line = first_line + loop_offset
    frames = []
    expanded = []

    def snapshot(local, current=None, final=False):
        best_g = dict(local["best_g"])
        parents = dict(local["parent"])
        open_entries = sorted(entry for entry in local["frontier"] if entry[3] == best_g.get(entry[4]))
        chain = []
        if current is not None:
            chain = [current]
            while chain[-1] != start:
                chain.append(parents[chain[-1]])
            chain.reverse()
        elif not frames:
            chain = [start]
        frames.append({
            "stage": len(frames), "current": current, "final": final,
            "expanded": list(expanded),
            "open": [{"position": entry[4], "g": entry[3], "h": entry[1], "f": entry[0], "queue_sequence": entry[2]} for entry in open_entries],
            "discovered": [{"position": point, "g": g, "h": lab.manhattan(point, goal), "f": g + lab.manhattan(point, goal)} for point, g in sorted(best_g.items())],
            "parent_chain": chain, "stats": asdict(local["stats"]),
        })

    def tracer(frame, event, arg):
        if frame.f_code is not search.__code__:
            return None
        if event == "line" and frame.f_lineno == loop_line:
            current = frame.f_locals.get("current")
            if current is None:
                snapshot(frame.f_locals)
            elif current not in expanded:
                expanded.append(current)
                snapshot(frame.f_locals, current)
        elif event == "return" and isinstance(arg, lab.AStarResult) and arg.path:
            snapshot(frame.f_locals, goal, final=True)
        return tracer

    previous = sys.gettrace()
    try:
        sys.settrace(tracer)
        result = lab.astar(grid, start, goal, lab.manhattan)
    finally:
        sys.settrace(previous)

    stored_path = RESULTS / "base" / "maze_sample_path.svg"
    svg = ET.parse(stored_path).getroot()
    svg_namespace = {"s": "http://www.w3.org/2000/svg"}
    polyline = svg.find("s:polyline", svg_namespace)
    if polyline is None:
        raise ValueError("已有结果缺少路径折线")
    saved_path = []
    for pair in polyline.attrib["points"].split():
        x, y = map(float, pair.split(","))
        saved_path.append((round((y - 72) / 48), round((x - 72) / 48)))
    saved_walls = set()
    for rect in svg.findall("s:rect", svg_namespace):
        if rect.attrib.get("fill") == "#425466":
            saved_walls.add((round((float(rect.attrib["y"]) - 48) / 48), round((float(rect.attrib["x"]) - 48) / 48)))
    actual_walls = {(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value is None}
    if result.path != saved_path or actual_walls != saved_walls:
        raise ValueError("重放结果与已保存地图/路径不一致，请检查输入版本")
    assert len(frames) == 9 and result.cost == 7 and result.stats.expanded == 7
    assert result.stats.generated == 11 and len(frames[-1]["open"]) == 3
    assert frames[-1]["parent_chain"] == result.path
    return {
        "source": "grid_search.astar 的确定性重放；最终路径与已存 SVG 核对一致",
        "saved_svg": str(stored_path.resolve()),
        "saved_svg_sha256": hashlib.sha256(stored_path.read_bytes()).hexdigest(),
        "algorithm_sha256": hashlib.sha256(Path(lab.__file__).read_bytes()).hexdigest(),
        "grid": MAZE_SAMPLE, "start": start, "goal": goal,
        "heuristic": "Manhattan", "priority": ["f", "h", "insertion_sequence"],
        "neighbor_order": lab.DIRECTIONS, "path": result.path, "cost": result.cost,
        "stats": asdict(result.stats),
        "frame_semantics": "初始化；每次非终点扩展完成后的快照；终点出队并完成父链回溯",
    }, frames


def text(x, y, value, size=16, color=None, *, weight=400, anchor="start", family=None):
    face = f' font-family="{family}"' if family else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color or COLORS["ink"]}" text-anchor="{anchor}"{face}>{html.escape(str(value))}</text>'


def rect(x, y, w, h, fill, stroke="none", radius=0, stroke_width=1):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'


def definitions():
    return '''<defs>
      <pattern id="wall-hatch" patternUnits="userSpaceOnUse" width="9" height="9"><path d="M-2,2L2,-2M0,9L9,0M7,11L11,7" stroke="#FFFFFF" opacity=".09"/></pattern>
      <filter id="shadow" x="-8%" y="-8%" width="116%" height="120%"><feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#23466B" flood-opacity=".06"/></filter>
      <style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif}</style>
    </defs>'''


def draw_grid(frame, x, y, cell=56):
    parts = []
    metric_labels = []
    expanded = {tuple(point) for point in frame["expanded"]}
    opened = {tuple(entry["position"]) for entry in frame["open"]}
    discovered = {tuple(entry["position"]): entry for entry in frame["discovered"]}
    current = tuple(frame["current"]) if frame["current"] is not None else None
    chain = [tuple(point) for point in frame["parent_chain"]]
    start, goal = (0, 0), (3, 4)
    pop_order = {point: i + 1 for i, point in enumerate(frame["expanded"])}
    if frame["final"]:
        pop_order[goal] = 8
    for index in range(5):
        parts.append(text(x + (index + .5) * cell, y - 10, index, 13, COLORS["muted"], anchor="middle"))
        parts.append(text(x - 15, y + index * cell + cell * .57, index, 13, COLORS["muted"], anchor="middle"))
    for r, row in enumerate(MAZE_SAMPLE):
        for c, value in enumerate(row):
            point = (r, c)
            xx, yy = x + c * cell, y + r * cell
            fill = COLORS["white"]
            border = COLORS["grid"]
            if value == "X":
                fill, border = COLORS["wall"], COLORS["wall"]
            elif point in expanded:
                fill = COLORS["expanded"]
            elif point in opened:
                fill = COLORS["open"]
            if point == current:
                fill = COLORS["green_bg"] if frame["final"] else COLORS["current_bg"]
            parts.append(rect(xx+1, yy+1, cell-2, cell-2, fill, border, 6))
            if value == "X":
                parts.append(rect(xx+1, yy+1, cell-2, cell-2, "url(#wall-hatch)", radius=6))
                parts.append(text(xx+cell/2, yy+cell*.57, "×", 21, "#C0CCDA", anchor="middle"))
            elif point not in discovered:
                parts.append(text(xx+cell/2, yy+cell*.54, "E" if point == goal else "·", 20, COLORS["green"] if point == goal else "#CBD5DF", anchor="middle", weight=600))
            if point in discovered:
                entry = discovered[point]
                # 在路径线上方重绘底色与小字，防止竖向箭头穿过 g+h=f。
                metric_labels.append(rect(xx+7, yy+cell-20, cell-14, 15, fill, radius=3))
                metric_labels.append(text(xx+cell/2, yy+cell-9, f'{entry["g"]}+{entry["h"]}={entry["f"]}', 11.5, COLORS["muted"], anchor="middle", family="Consolas,monospace"))

    route_color = COLORS["green"] if frame["final"] else COLORS["blue"]
    centers = [(x+(c+.5)*cell, y+r*cell+22) for r, c in chain]
    for (ax, ay), (bx, by) in zip(centers, centers[1:]):
        parts.append(f'<path d="M{ax},{ay}L{bx},{by}" stroke="{route_color}" stroke-width="3" fill="none" opacity=".85"/>')
        dx, dy = (bx-ax)/cell, (by-ay)/cell
        tx, ty = ax + (bx-ax)*.63, ay + (by-ay)*.63
        parts.append(f'<path d="M{tx-5*dx+3.5*dy},{ty-5*dy-3.5*dx}L{tx},{ty}L{tx-5*dx-3.5*dy},{ty-5*dy+3.5*dx}" stroke="{route_color}" stroke-width="2" fill="none"/>')

    parts.extend(metric_labels)
    for r, row in enumerate(MAZE_SAMPLE):
        for c, value in enumerate(row):
            point = r, c
            if value == "X":
                continue
            xx, yy = x + c * cell, y + r * cell
            if point in pop_order:
                is_current = point == current
                color = (COLORS["green"] if frame["final"] else COLORS["current"]) if is_current else COLORS["blue"]
                if frame["final"]:
                    color = COLORS["green"]
                parts.append(f'<circle cx="{xx+cell/2}" cy="{yy+22}" r="13" fill="{color}" stroke="white" stroke-width="2"/>')
                parts.append(text(xx+cell/2, yy+27, pop_order[point], 16, COLORS["white"], weight=600, anchor="middle"))
            elif point in opened:
                parts.append(text(xx+cell/2, yy+28, "S" if point == start else ("E" if point == goal else "○"), 20, COLORS["open_ink"], anchor="middle", weight=600))
            if point in (start, goal) and point in pop_order:
                parts.append(text(xx+7, yy+13, "S" if point == start else "E", 10, COLORS["blue"] if point == start else COLORS["green"], weight=600))
    return "".join(parts)


def panel(frame, x, y, width=488, height=440):
    stage = frame["stage"]
    title, subtitle = HEADINGS[stage]
    is_final = frame["final"]
    accent = COLORS["green"] if is_final else COLORS["blue"]
    parts = [f'<g transform="translate({x},{y})">',
             f'<rect width="{width}" height="{height}" rx="16" fill="white" filter="url(#shadow)" stroke="{COLORS["green"] if is_final else "#E2E9F1"}" stroke-width="{2 if is_final else 1}"/>',
             rect(22, 19, 34, 29, COLORS["green_bg"] if is_final else "#EAF0FA", radius=8),
             text(39, 40, f"{stage:02d}", 15, accent, weight=700, anchor="middle"),
             text(67, 41, title, 21, weight=600),
             text(24, 70, subtitle, 14, COLORS["muted"]),
             draw_grid(frame, 104, 102),
             f'<path d="M24,398H464" stroke="#E8EDF3"/>']
    current = frame["current"]
    if current is None:
        status = "S=(0,0)    g=0  h=7  f=7"
    else:
        entry = next(item for item in frame["discovered"] if tuple(item["position"]) == tuple(current))
        status = f'{coord(current)}    g={entry["g"]}  h={entry["h"]}  f={entry["f"]}'
    parts += [text(24, 424, status, 14, accent, weight=600), text(width-24, 424, f'Open: {len(frame["open"])}', 13, COLORS["muted"], anchor="end"), '</g>']
    return "".join(parts)


def overview_svg(meta, frames):
    width, height = 1640, 1834
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
             '<title id="title">题目一：A* 最短路径的形成过程</title>',
             '<desc id="desc">九幅按顺序排列的网格图，展示初始化、七次扩展、终点出队和父节点回溯。最短路为七步。</desc>',
             definitions(), rect(0, 0, width, height, COLORS["paper"]),
             text(64, 50, "SEARCH ALGORITHMS  /  EXPERIMENT 02", 13, COLORS["muted"], weight=600),
             text(64, 105, "题目一  ·  最短路径的形成过程", 38, weight=700),
             text(64, 143, "A* 逐步搜索  |  四方向单位代价  |  h 为曼哈顿距离  |  S=(0,0)，E=(3,4)", 18, COLORS["muted"])]
    for x, value, label in ((1110, "7", "最短步数"), (1268, "7", "扩展节点"), (1426, "11", "生成节点")):
        parts += [rect(x, 52, 140, 101, "white", "#E1E9F2", 12), text(x+18, 99, value, 32, COLORS["blue"], weight=700), text(x+18, 132, label, 14, COLORS["muted"])]
    for x, fill, label in ((64, COLORS["wall"], "障碍"), (184, COLORS["open"], "候选 Open"), (370, COLORS["expanded"], "已扩展"), (525, COLORS["current_bg"], "本步取出")):
        parts += [rect(x, 182, 19, 19, fill, COLORS["grid"], 4), text(x+29, 197, label, 15)]
    parts += [f'<path d="M721,191H757" stroke="{COLORS["blue"]}" stroke-width="3"/>', text(767, 197, "当前父链", 15),
              f'<path d="M925,191H961" stroke="{COLORS["green"]}" stroke-width="3"/>', text(971, 197, "最终路径", 15),
              text(1568, 197, "圆内数字：出队次序；格内小字：g+h=f", 14, COLORS["muted"], anchor="end")]
    for frame in frames:
        index = frame["stage"]
        parts.append(panel(frame, 64+(index%3)*512, 234+(index//3)*464))
    parts += [rect(64, 1644, 1512, 136, "white", "#E0E8F1", 14),
              text(88, 1678, "最短路径  ·  7 条边 / 8 个坐标", 19, COLORS["green"], weight=600),
              text(88, 1711, " → ".join(coord(point) for point in meta["path"]), 18, weight=500),
              text(88, 1748, "取最小 f；同 f 优先较小 h，再按入队先后。发现 E 不结束，E 出队后才沿父节点回溯。", 16, COLORS["muted"]),
              text(64, 1810, "数据：原 A* 按相同规则重放，并与已存地图和路径核对。扩展数不含终点；生成数含起点；本例共出队 8 次。", 14, COLORS["muted"]),
              '</svg>']
    return "".join(parts)


def write_animation(output, frames):
    svgs = []
    for frame in frames:
        svgs.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 488 440" role="img">{definitions()}{panel(frame,0,0)}</svg>')
    payload = json.dumps({"frames": frames, "svgs": svgs, "headings": HEADINGS}, ensure_ascii=False).replace("</", "<\\/")
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>题目一 · A* 最短路径形成过程</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#19354b;font:16px/1.7 "Microsoft YaHei",sans-serif}main{max-width:1120px;margin:36px auto;padding:0 24px}h1{font-size:30px;margin-bottom:6px}.muted{color:#60778b}.layout{display:grid;grid-template-columns:1.15fr 1fr;gap:28px;margin-top:24px}.stage svg{width:100%;display:block}.side{background:white;border:1px solid #e0e8f1;border-radius:16px;padding:24px}h2{font-size:19px;margin:0 0 14px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:center;padding:8px;border-bottom:1px solid #e7edf3}th{color:#60778b;background:#f6f8fb}.controls{display:flex;align-items:center;gap:12px;margin:20px 0}button{border:1px solid #ccd8e5;border-radius:8px;background:white;color:#19354b;padding:8px 16px;font:inherit;cursor:pointer}#play{background:#316bc5;color:white;border-color:#316bc5}input{flex:1;accent-color:#316bc5;min-width:60px}.note{padding:14px 18px;border-left:3px solid #12856b;background:#edf7f3;font-size:14px}.legend{display:flex;flex-wrap:wrap;gap:18px;font-size:14px;margin-top:18px}.swatch{display:inline-block;width:15px;height:15px;border-radius:3px;vertical-align:-2px;margin-right:6px;border:1px solid #d9e2ec}a{color:#316bc5}.queue-note{font-size:13px;color:#60778b}@media(max-width:780px){.layout{grid-template-columns:1fr}main{padding:0 14px;margin:20px auto}h1{font-size:24px}.controls{gap:6px}button{padding:7px 9px}}
</style><main><div class="muted">实验二 / A* 搜索过程</div><h1>题目一 · 最短路径的形成过程</h1><div class="muted">四方向移动，步长为 1；h 为曼哈顿距离。可以播放，或逐步检查候选集的选择。</div>
<div class="legend"><span><i class="swatch" style="background:#d9f2ed"></i>候选 Open</span><span><i class="swatch" style="background:#dfeafb"></i>已扩展</span><span><i class="swatch" style="background:#fff0dc"></i>本步取出</span><span><i class="swatch" style="background:#42556a"></i>障碍</span><span>蓝线：当前父链　绿线：最终路径</span></div>
<div class="layout"><div class="stage" id="stage"></div><section class="side"><h2 id="heading"></h2><p id="description"></p><h2>Open · 按实际优先级排列</h2><table><thead><tr><th>坐标</th><th>g</th><th>h</th><th>f</th><th>入队序号</th></tr></thead><tbody id="queue"></tbody></table><p class="queue-note">先比较 f，再比较 h，最后比较入队序号。表中是本阶段结束后的候选集。</p><p id="counts" class="muted"></p></section></div>
<div class="controls"><button id="prev">上一步</button><button id="play">播放</button><button id="next">下一步</button><input aria-label="搜索阶段" id="slider" type="range" min="0" max="8" value="0"><span id="progress">0 / 8</span></div>
<p class="note">图中小字为 g+h=f，大号数字为出队次序。发现终点不立即停止；终点从队列取出后才确认最短路并回溯。最终最短路为 7 步，共扩展 7 个非终点节点。</p>
<p><a href="maze_search_process.svg">查看完整九阶段矢量图</a> · <a href="maze_search_process.png">下载高清 PNG</a> · <a href="maze_search_trace.json">逐步原始数据</a></p><p class="queue-note">原始文件只记录最终路径；本演示按相同 A* 实现确定性重放，并已核对保存的地图与路径。</p></main>
<script>const data=__DATA__;let step=0,timer=null;const el=id=>document.getElementById(id);function render(){let f=data.frames[step];el('stage').innerHTML=data.svgs[step];el('heading').textContent=String(step).padStart(2,'0')+' · '+data.headings[step][0];el('description').textContent=data.headings[step][1];el('queue').innerHTML=f.open.map(e=>`<tr><td>(${e.position.join(',')})</td><td>${e.g}</td><td>${e.h}</td><td>${e.f}</td><td>${e.queue_sequence}</td></tr>`).join('');el('counts').textContent=`已扩展 ${f.stats.expanded} 个节点 · 已生成 ${f.stats.generated} 个条目 · 已出队 ${f.stats.popped} 次`;el('slider').value=step;el('progress').textContent=step+' / 8';el('prev').disabled=step===0;el('next').disabled=step===8;}function stop(){clearInterval(timer);timer=null;el('play').textContent='播放';}el('prev').onclick=()=>{stop();step=Math.max(0,step-1);render();};el('next').onclick=()=>{stop();step=Math.min(8,step+1);render();};el('slider').oninput=e=>{stop();step=Number(e.target.value);render();};el('play').onclick=()=>{if(timer){stop();return;}if(step===8)step=0;render();el('play').textContent='暂停';timer=setInterval(()=>{step++;render();if(step===8)stop();},1500);};render();</script></html>'''
    (output / "maze_search_animation.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPRODUCED / "maze_process")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta, frames = record_search()
    (args.output / "maze_search_trace.json").write_text(json.dumps({"metadata": meta, "frames": frames}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "maze_search_trace.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["stage", "title", "current", "g", "h", "f", "open_in_priority_order", "expanded", "generated", "popped", "parent_chain"])
        writer.writeheader()
        for frame in frames:
            current = frame["current"]
            point = current if current is not None else (0, 0)
            entry = next(item for item in frame["discovered"] if tuple(item["position"]) == tuple(point))
            writer.writerow({"stage": frame["stage"], "title": HEADINGS[frame["stage"]][0], "current": coord(point), "g": entry["g"], "h": entry["h"], "f": entry["f"], "open_in_priority_order": "; ".join(f'{coord(item["position"])}:f={item["f"]},h={item["h"]}' for item in frame["open"]), "expanded": frame["stats"]["expanded"], "generated": frame["stats"]["generated"], "popped": frame["stats"]["popped"], "parent_chain": " -> ".join(coord(item) for item in frame["parent_chain"])})
    (args.output / "maze_search_process.svg").write_text(overview_svg(meta, frames), encoding="utf-8")
    write_animation(args.output, frames)
    print(json.dumps({"output": str(args.output.resolve()), "cost": meta["cost"], "stats": meta["stats"], "path_matches_saved_svg": True, "stages": len(frames)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
