"""四邻接网格的 A* 内核、输入校验和路径辅助函数。"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence


Position = tuple[int, int]
Grid = Sequence[Sequence[Optional[int]]]
Heuristic = Callable[[Position, Position], int]
DIRECTIONS: tuple[Position, ...] = ((-1, 0), (0, -1), (0, 1), (1, 0))


@dataclass
class AStarStats:
    generated: int = 0
    expanded: int = 0
    popped: int = 0
    stale_popped: int = 0
    peak_frontier: int = 0


@dataclass
class AStarResult:
    path: list[Position]
    cost: Optional[int]
    stats: AStarStats


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def zero_heuristic(_: Position, __: Position) -> int:
    return 0


def grid_width(grid: Grid, *, unit_cost: bool = False) -> int:
    if not grid or not grid[0]:
        raise ValueError("grid must be a non-empty rectangular matrix")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError("grid rows must have equal length")
    if any(
        value is not None and (not isinstance(value, int) or value < 0)
        for row in grid for value in row
    ):
        raise ValueError("entry costs must be non-negative integers or None")
    if unit_cost and any(value not in (None, 1) for row in grid for value in row):
        raise ValueError("BFS requires unit entry costs")
    return width


def valid_cell(grid: Grid, width: int, position: Position) -> bool:
    r, c = position
    return 0 <= r < len(grid) and 0 <= c < width and grid[r][c] is not None


def astar(
    grid: Grid,
    start: Position,
    goal: Position,
    heuristic: Heuristic = zero_heuristic,
    *,
    tie_break: str = "small_h",
) -> AStarResult:
    """在四邻接网格上搜索；同 f 时可用小 h 优先或 FIFO。"""
    width = grid_width(grid)
    if tie_break not in ("small_h", "fifo"):
        raise ValueError("tie_break must be small_h or fifo")
    return _astar_search(grid, width, start, goal, heuristic, prefer_small_h=tie_break == "small_h")


def _astar_search(
    grid: Grid,
    width: int,
    start: Position,
    goal: Position,
    heuristic: Heuristic,
    *,
    prefer_small_h: bool,
) -> AStarResult:
    """搜索已校验的地图，供同图多次查询共用输入校验。"""
    rows = len(grid)

    def valid(position: Position) -> bool:
        r, c = position
        return 0 <= r < rows and 0 <= c < width and grid[r][c] is not None

    if not valid(start) or not valid(goal):
        return AStarResult([], None, AStarStats())

    sequence = itertools.count()
    start_h = heuristic(start, goal)
    # 相同 f 时优先 h 较小的节点，常能更直接地朝目标推进；不影响最优性。
    frontier: list[tuple[int, int, int, int, Position]] = [
        (start_h, start_h if prefer_small_h else 0, next(sequence), 0, start)
    ]
    best_g: dict[Position, int] = {start: 0}
    parent: dict[Position, Position] = {}
    stats = AStarStats(generated=1, peak_frontier=1)

    while frontier:
        _, _, _, queued_g, current = heapq.heappop(frontier)
        stats.popped += 1
        if queued_g != best_g.get(current):
            stats.stale_popped += 1
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return AStarResult(path, queued_g, stats)

        stats.expanded += 1
        r, c = current
        for dr, dc in DIRECTIONS:
            neighbor = (r + dr, c + dc)
            if not valid(neighbor):
                continue
            nr, nc = neighbor
            step_cost = grid[nr][nc]
            assert step_cost is not None
            candidate_g = queued_g + step_cost
            if candidate_g >= best_g.get(neighbor, math.inf):
                continue
            best_g[neighbor] = candidate_g
            parent[neighbor] = current
            h = heuristic(neighbor, goal)
            heapq.heappush(
                frontier,
                (candidate_g + h, h if prefer_small_h else 0, next(sequence), candidate_g, neighbor),
            )
            stats.generated += 1
            if len(frontier) > stats.peak_frontier:
                stats.peak_frontier = len(frontier)

    return AStarResult([], None, stats)


def char_grid_to_costs(rows: Sequence[str], *, goal_free: bool = False) -> list[list[Optional[int]]]:
    result: list[list[Optional[int]]] = []
    for row in rows:
        converted: list[Optional[int]] = []
        for cell in row:
            if cell == "X":
                converted.append(None)
            elif cell.isdigit():
                converted.append(int(cell))
            elif goal_free and cell == "E":
                converted.append(0)
            else:
                converted.append(1)
        result.append(converted)
    return result


def neighbors(grid: Grid, width: int, point: Position) -> Iterable[Position]:
    r, c = point
    for dr, dc in DIRECTIONS:
        neighbor = (r + dr, c + dc)
        if valid_cell(grid, width, neighbor):
            yield neighbor


def path_to_root(point: Position, parent: dict[Position, Position]) -> list[Position]:
    path = [point]
    while point in parent:
        point = parent[point]
        path.append(point)
    return path
