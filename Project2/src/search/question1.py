"""题目一：单位代价迷宫的 A* 与 BFS。"""

from collections import deque
from math import inf
from typing import Optional, Sequence

from src.search.grid_search import (
    AStarResult, AStarStats, Grid, Position, astar, manhattan, neighbors,
    path_to_root, valid_cell, grid_width,
)


MAZE_SAMPLE = [
    "S..X.",
    ".X...",
    ".X.X.",
    "...XE",
    "XX...",
]


def solve_maze(
    start: Position,
    goal: Position,
    maze: Sequence[Sequence[object]],
) -> list[Position]:
    """实验题一接口：输入字符/符号网格，返回一条最短坐标路径或空列表。"""
    costs: list[list[Optional[int]]] = []
    for row in maze:
        costs.append([
            None if cell is None or str(cell).upper() == "X" else 1
            for cell in row
        ])
    return astar(costs, start, goal, manhattan).path


def bfs(grid: Grid, start: Position, goal: Position) -> AStarResult:
    width = grid_width(grid, unit_cost=True)
    stats = AStarStats()
    if not valid_cell(grid, width, start) or not valid_cell(grid, width, goal):
        return AStarResult([], None, stats)
    queue = deque([start])
    seen = {start}
    parent: dict[Position, Position] = {}
    stats.generated = stats.peak_frontier = 1
    while queue:
        point = queue.popleft()
        stats.popped += 1
        if point == goal:
            path = path_to_root(point, parent)[::-1]
            return AStarResult(path, len(path) - 1, stats)
        stats.expanded += 1
        for neighbor in neighbors(grid, width, point):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            parent[neighbor] = point
            queue.append(neighbor)
            stats.generated += 1
            stats.peak_frontier = max(stats.peak_frontier, len(queue))
    return AStarResult([], None, stats)


def bidirectional_bfs(grid: Grid, start: Position, goal: Position) -> AStarResult:
    width = grid_width(grid, unit_cost=True)
    stats = AStarStats()
    if not valid_cell(grid, width, start) or not valid_cell(grid, width, goal):
        return AStarResult([], None, stats)
    if start == goal:
        return AStarResult([start], 0, AStarStats(generated=1, popped=1, peak_frontier=1))

    queues = (deque([start]), deque([goal]))
    distances = ({start: 0}, {goal: 0})
    parents: tuple[dict[Position, Position], dict[Position, Position]] = ({}, {})
    depths = [0, 0]
    stats.generated = stats.peak_frontier = 2
    best = inf
    meeting = None
    while queues[0] and queues[1] and best > sum(depths):
        side = 0 if len(queues[0]) <= len(queues[1]) else 1
        queue = queues[side]
        distance, other_distance = distances[side], distances[1 - side]
        parent = parents[side]
        # Each queue starts the iteration with exactly one complete distance layer.
        for _ in range(len(queue)):
            point = queue.popleft()
            stats.popped += 1
            stats.expanded += 1
            for neighbor in neighbors(grid, width, point):
                if neighbor in distance:
                    continue
                distance[neighbor] = depths[side] + 1
                parent[neighbor] = point
                queue.append(neighbor)
                stats.generated += 1
                stats.peak_frontier = max(stats.peak_frontier, len(queues[0]) + len(queues[1]))
                joined = distance[neighbor] + other_distance.get(neighbor, inf)
                if joined < best:
                    best, meeting = joined, neighbor
        depths[side] += 1

    if meeting is None:
        return AStarResult([], None, stats)
    path = path_to_root(meeting, parents[0])[::-1] + path_to_root(meeting, parents[1])[1:]
    return AStarResult(path, len(path) - 1, stats)


if __name__ == "__main__":
    print(solve_maze((0, 0), (3, 4), MAZE_SAMPLE))
