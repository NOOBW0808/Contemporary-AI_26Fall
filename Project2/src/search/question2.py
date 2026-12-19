"""题目二：加权地形 A* 与同终点批量最短路。"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf
from typing import Iterable, Optional, Sequence

from src.search.grid_search import (
    Grid, Heuristic, Position, _astar_search, astar, grid_width, manhattan,
    neighbors, path_to_root, valid_cell,
)


WEIGHTED_SAMPLE = [
    "S1181",
    "18311",
    "18181",
    "11181",
    "8811E",
]


def weighted_safe_heuristic(grid: Grid, goal: Position) -> Heuristic:
    """下界适用于进入终点免费、其余进入费用非负的栅格。"""
    non_goal_costs = [
        value
        for r, row in enumerate(grid)
        for c, value in enumerate(row)
        if value is not None and (r, c) != goal
    ]
    minimum = min(non_goal_costs, default=0)

    def estimate(position: Position, destination: Position) -> int:
        if destination != goal:
            raise ValueError("this heuristic was prepared for a different goal")
        # 进入 goal 免费，所以至少 D-1 次进入普通格。
        return minimum * max(manhattan(position, destination) - 1, 0)

    return estimate


def solve_weighted(
    start: Position,
    goal: Position,
    terrain: Sequence[Sequence[object]],
) -> int:
    """实验题二接口：费用按进入格子计，E 不收费；无解返回 -1。"""
    costs: list[list[Optional[int]]] = []
    for row_index, row in enumerate(terrain):
        converted: list[Optional[int]] = []
        for col_index, cell in enumerate(row):
            if cell is None or str(cell).upper() == "X":
                converted.append(None)
            elif (row_index, col_index) == goal:
                converted.append(0)
            elif isinstance(cell, int):
                converted.append(cell)
            elif str(cell).isdigit():
                converted.append(int(str(cell)))
            else:
                converted.append(1)
        costs.append(converted)
    heuristic = weighted_safe_heuristic(costs, goal)
    result = astar(costs, start, goal, heuristic)
    return -1 if result.cost is None else result.cost


@dataclass
class BatchResult:
    routes: list[tuple[list[Position], int | None]]
    expanded: int


def repeated_astar(grid: Grid, starts: Iterable[Position], goal: Position) -> BatchResult:
    """共用输入校验和安全下界，各起点独立搜索与恢复路径。"""
    width = grid_width(grid)
    heuristic = weighted_safe_heuristic(grid, goal)
    routes = []
    expanded = 0
    for start in starts:
        result = _astar_search(grid, width, start, goal, heuristic, prefer_small_h=True)
        routes.append((result.path, result.cost))
        expanded += result.stats.expanded
    return BatchResult(routes, expanded)


def reverse_dijkstra(grid: Grid, starts: Iterable[Position], goal: Position) -> BatchResult:
    """一次反向搜索，按输入顺序返回路径与费用，保留重复起点。"""
    width = grid_width(grid)
    starts = tuple(starts)
    pending = {start for start in starts if valid_cell(grid, width, start)}
    if not pending or not valid_cell(grid, width, goal):
        return BatchResult([([], None) for _ in starts], 0)

    distance = {goal: 0}
    settled: set[Position] = set()
    next_step: dict[Position, Position] = {}
    frontier = [(0, goal)]
    expanded = 0
    while frontier:
        cost, point = heappop(frontier)
        if cost != distance[point]:
            continue
        settled.add(point)
        pending.discard(point)
        if not pending:
            break
        expanded += 1
        r, c = point
        # Reverse point -> predecessor uses the original predecessor -> point cost.
        entry_cost = grid[r][c]
        assert entry_cost is not None
        for predecessor in neighbors(grid, width, point):
            candidate = cost + entry_cost
            if candidate < distance.get(predecessor, inf):
                distance[predecessor] = candidate
                next_step[predecessor] = point
                heappush(frontier, (candidate, predecessor))

    routes = [
        (path_to_root(start, next_step), distance[start]) if start in settled else ([], None)
        for start in starts
    ]
    return BatchResult(routes, expanded)


if __name__ == "__main__":
    print(solve_weighted((0, 0), (4, 4), WEIGHTED_SAMPLE))
