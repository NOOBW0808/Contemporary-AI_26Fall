"""题目四：宝藏费用矩阵与限深对抗搜索。"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Optional

from src.search.grid_search import Position, astar, manhattan
from src.search.question3 import GameStats


@dataclass
class GameResult:
    best_target: Optional[str]
    best_value: int
    stats: GameStats


TREASURE_GRID: list[list[Optional[int]]] = [
    [1, 1, 1, None, 2, 1, 1],
    [1, None, 6, None, 1, None, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [None, 1, None, 8, None, 1, None],
    [1, 1, 1, 1, 1, 1, 1],
    [1, None, 9, None, 1, None, 1],
    [1, 1, 1, None, 1, 1, 1],
]

LOCATIONS: dict[str, Position] = {
    "A": (0, 0),
    "B": (6, 6),
    "T1": (0, 6),
    "T2": (2, 2),
    "T3": (4, 4),
    "T4": (6, 0),
}

TREASURE_VALUES: dict[str, int] = {"T1": 9, "T2": 6, "T3": 7, "T4": 7}
TREASURE_NAMES = tuple(TREASURE_VALUES)


def treasure_distance_matrix() -> dict[str, dict[str, Optional[int]]]:
    """返回有向最短费用；进入格子的费用不同，故矩阵不保证对称。"""
    distances: dict[str, dict[str, Optional[int]]] = {}
    for source_name, source in LOCATIONS.items():
        distances[source_name] = {}
        for target_name, target in LOCATIONS.items():
            # 该地图所有合法格的进入费用至少为 1，曼哈顿距离可作下界。
            result = astar(TREASURE_GRID, source, target, manhattan)
            distances[source_name][target_name] = result.cost
    return distances


def _action_gain(
    player_position: str,
    target: str,
    distances: dict[str, dict[str, Optional[int]]],
) -> Optional[int]:
    distance = distances[player_position][target]
    if distance is None:
        return None
    return TREASURE_VALUES[target] - distance


def treasure_search(
    distances: dict[str, dict[str, Optional[int]]],
    depth: int,
    *,
    use_alpha_beta: bool,
    order: str = "input",
) -> GameResult:
    """搜索 A→B 的零和博弈；排序按行动者即时净收益从高到低。"""
    stats = GameStats()

    def choices(position: str, remaining: tuple[str, ...]) -> list[tuple[str, int]]:
        possible = [
            (target, gain)
            for target in remaining
            if (gain := _action_gain(position, target, distances)) is not None
        ]
        started = time.perf_counter_ns()
        if order == "input":
            ordered = possible
        elif order == "reverse":
            ordered = list(reversed(possible))
        elif order == "greedy":
            ordered = sorted(possible, key=lambda item: -item[1])
        else:
            raise ValueError(f"unsupported treasure action order: {order}")
        stats.ordering_ns += time.perf_counter_ns() - started
        return ordered

    def value(
        position_a: str,
        position_b: str,
        remaining: tuple[str, ...],
        score_a: int,
        score_b: int,
        maximizing: bool,
        remaining_depth: int,
        alpha: float,
        beta: float,
    ) -> int:
        stats.calls += 1
        if remaining_depth == 0 or not remaining:
            stats.leaves += 1
            return score_a - score_b

        actor_position = position_a if maximizing else position_b
        actions = choices(actor_position, remaining)
        if not actions:
            stats.leaves += 1
            return score_a - score_b

        best = -math.inf if maximizing else math.inf
        for index, (target, gain) in enumerate(actions):
            next_remaining = tuple(name for name in remaining if name != target)
            if maximizing:
                child = value(
                    target, position_b, next_remaining, score_a + gain, score_b,
                    False, remaining_depth - 1, alpha, beta,
                )
                best = max(best, child)
                alpha = max(alpha, best)
            else:
                child = value(
                    position_a, target, next_remaining, score_a, score_b + gain,
                    True, remaining_depth - 1, alpha, beta,
                )
                best = min(best, child)
                beta = min(beta, best)
            if use_alpha_beta and alpha >= beta:
                stats.pruned_children += len(actions) - index - 1
                break
        return int(best)

    root_actions = choices("A", TREASURE_NAMES)
    if depth <= 0 or not root_actions:
        stats.calls = 1
        stats.leaves = 1
        return GameResult(None, 0, stats)

    stats.calls = 1  # 根节点计入访问次数。
    best_target: Optional[str] = None
    best_value = -math.inf
    alpha, beta = -math.inf, math.inf
    for index, (target, gain) in enumerate(root_actions):
        next_remaining = tuple(name for name in TREASURE_NAMES if name != target)
        candidate = value(
            target, "B", next_remaining, gain, 0, False,
            depth - 1, alpha, beta,
        )
        if candidate > best_value:
            best_value, best_target = candidate, target
        alpha = max(alpha, best_value)
        if use_alpha_beta and alpha >= beta:
            stats.pruned_children += len(root_actions) - index - 1
            break

    return GameResult(best_target, int(best_value), stats)


def treasure_root_details(
    distances: dict[str, dict[str, Optional[int]]],
    depth: int,
) -> list[dict[str, object]]:
    """为每个固定首步完整求值，不把 Alpha-Beta 的界限值当成精确值。"""
    def continuation(a: str, b: str, remaining: tuple[str, ...], maximizing: bool, left: int) -> tuple[int, list[str]]:
        if left == 0 or not remaining:
            return 0, []
        choices: list[tuple[int, list[str]]] = []
        for target in remaining:
            gain = _action_gain(a if maximizing else b, target, distances)
            if gain is None:
                continue
            future, line = continuation(
                target if maximizing else a, b if maximizing else target,
                tuple(item for item in remaining if item != target),
                not maximizing, left - 1,
            )
            choices.append(((gain if maximizing else -gain) + future, [target, *line]))
        if not choices:
            return 0, []
        choose = max if maximizing else min
        return choose(choices, key=lambda item: item[0])

    rows: list[dict[str, object]] = []
    for target in TREASURE_NAMES:
        gain = _action_gain("A", target, distances)
        if gain is None:
            continue
        future, line = continuation(target, "B", tuple(name for name in TREASURE_NAMES if name != target), False, depth - 1)
        rows.append({"depth": depth, "first_target": target, "immediate_gain_a": gain, "exact_value": gain + future, "optimal_line": " -> ".join([target, *line])})
    return rows


def main() -> None:
    distances = treasure_distance_matrix()
    labels = ["A", "B", *TREASURE_NAMES]
    print("距离矩阵（行列顺序：" + "、".join(labels) + "）")
    for source in labels:
        print([distances[source][target] for target in labels])
    for depth in (2, 4):
        for prune, method in ((False, "Minimax"), (True, "Alpha-Beta")):
            result = treasure_search(distances, depth, use_alpha_beta=prune)
            answer = {"best_target": result.best_target, "best_value": result.best_value}
            print(f"{method} H={depth}: {json.dumps(answer, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
