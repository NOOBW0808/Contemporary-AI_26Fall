"""五种搜索优化、基线和可复现拓展实验。

研究用接口见 search_variant；完整对比入口见 run_extensions.py。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence

from src.search.grid_search import astar, manhattan
from src.search.question4 import LOCATIONS, TREASURE_GRID, TREASURE_NAMES, TREASURE_VALUES

@dataclass
class VariantStats:
    calls: int = 0
    leaves: int = 0
    pruned_children: int = 0
    tt_lookups: int = 0
    tt_hits: int = 0
    tt_stores: int = 0
    pvs_researches: int = 0
    ordering_ns: int = 0
    exact_hits: int = 0
    lower_hits: int = 0
    upper_hits: int = 0
    bound_cutoffs: int = 0


@dataclass
class VariantResult:
    best_target: Optional[str]
    best_value: int
    stats: VariantStats


@dataclass
class TTEntry:
    value: int
    bound: str  # EXACT, LOWER, UPPER
    best_target: Optional[str]


VARIANTS: dict[str, dict[str, object]] = {
    "收益排序 Alpha-Beta": {"pruning": True, "ordering": "greedy", "tt": False, "pvs": False},
    "未来增量缓存 Minimax": {"pruning": False, "ordering": "input", "tt": True, "pvs": False},
    "置换表 Alpha-Beta": {"pruning": True, "ordering": "input", "tt": True, "pvs": False},
    "收益排序+置换表": {"pruning": True, "ordering": "greedy", "tt": True, "pvs": False},
    "排序+置换表+PVS": {"pruning": True, "ordering": "greedy", "tt": True, "pvs": True},
}
BASELINE_VARIANT = "Minimax"
BASELINES = {
    "Minimax": {"pruning": False, "ordering": "input", "tt": False, "pvs": False},
    "Alpha-Beta": {"pruning": True, "ordering": "input", "tt": False, "pvs": False},
}


def search_variant(
    names: Sequence[str],
    values: dict[str, int],
    distances: dict[str, dict[str, Optional[int]]],
    depth: int,
    variant_name: str,
    *,
    start_a: str = "A",
    start_b: str = "B",
    tt_policy: str = "all",
    tt_move_first: bool = True,
    root_trace: Optional[list[dict]] = None,
    root_order: Optional[str] = None,
    internal_order: Optional[str] = None,
) -> VariantResult:
    """对任意宝藏规模搜索未来收益。消融模式只过滤读取，所有表项照常写入。

    root_trace 记录各首步在实际窗口下的返回值，截断值不能当作精确首步值。
    root_order / internal_order 可分别覆盖根与内部顺序，供控制变量实验使用。
    不传覆盖值时沿用变体原来的排序与缓存行为。
    """
    if variant_name not in BASELINES and variant_name not in VARIANTS:
        raise ValueError(f"unknown variant: {variant_name}")
    if depth < 0 or depth > len(names):
        raise ValueError("depth must be between zero and the number of targets")
    if tt_policy not in ("all", "write_only", "exact", "bounds"):
        raise ValueError("unknown transposition-table policy")
    if any(order not in (None, "input", "greedy") for order in (root_order, internal_order)):
        raise ValueError("ordering must be input or greedy")
    if depth == 0 or not names:
        return VariantResult(None, 0, VariantStats(calls=1, leaves=1))
    config = BASELINES[variant_name] if variant_name in BASELINES else VARIANTS[variant_name]
    use_pruning = bool(config["pruning"])
    use_tt = bool(config["tt"])
    use_pvs = bool(config["pvs"])
    ordering = str(config["ordering"])
    root_order = ordering if root_order is None else root_order
    internal_order = ordering if internal_order is None else internal_order
    stats = VariantStats(calls=1)
    table: dict[tuple[str, str, tuple[str, ...], bool, int], TTEntry] = {}

    def gain_at(position: str, target: str) -> int:
        distance = distances[position][target]
        if distance is None:
            raise ValueError(f"target {target} is unreachable from {position}")
        return values[target] - distance

    def visit(
        position_a: str,
        position_b: str,
        remaining: tuple[str, ...],
        maximizing: bool,
        remaining_depth: int,
        alpha: float,
        beta: float,
    ) -> int:
        stats.calls += 1
        if remaining_depth == 0 or not remaining:
            stats.leaves += 1
            return 0

        original_alpha, original_beta = alpha, beta
        cached = None
        if use_tt:
            key = (position_a, position_b, remaining, maximizing, remaining_depth)
            stats.tt_lookups += 1
            cached = table.get(key)
            if cached is not None and (
                tt_policy == "write_only"
                or (tt_policy == "exact" and cached.bound != "EXACT")
                or (tt_policy == "bounds" and cached.bound == "EXACT")
            ):
                cached = None
            if cached is not None:
                stats.tt_hits += 1
                if cached.bound == "EXACT":
                    stats.exact_hits += 1
                    return cached.value
                if use_pruning and cached.bound == "LOWER":
                    stats.lower_hits += 1
                    alpha = max(alpha, cached.value)
                elif use_pruning and cached.bound == "UPPER":
                    stats.upper_hits += 1
                    beta = min(beta, cached.value)
                if use_pruning and alpha >= beta:
                    stats.bound_cutoffs += 1
                    return cached.value

        actor_position = position_a if maximizing else position_b
        move_list = [(target, gain_at(actor_position, target)) for target in remaining]
        started_order = time.perf_counter_ns()
        if internal_order == "greedy":
            move_list.sort(key=lambda action: (-action[1], action[0]))
        if tt_move_first and cached is not None and cached.best_target is not None:
            cached_move = next((action for action in move_list if action[0] == cached.best_target), None)
            if cached_move is not None:
                move_list.remove(cached_move)
                move_list.insert(0, cached_move)
        stats.ordering_ns += time.perf_counter_ns() - started_order

        best = -math.inf if maximizing else math.inf
        best_target: Optional[str] = None
        for index, (target, gain) in enumerate(move_list):
            delta = gain if maximizing else -gain
            next_a = target if maximizing else position_a
            next_b = position_b if maximizing else target
            next_remaining = tuple(item for item in remaining if item != target)

            def child_value(child_alpha: float, child_beta: float) -> int:
                # F(parent)=delta+F(child)，子窗口必须同步减去 delta。
                return delta + visit(
                    next_a, next_b, next_remaining, not maximizing,
                    remaining_depth - 1, child_alpha, child_beta,
                )

            if use_pvs and index > 0:
                if maximizing:
                    null_alpha = alpha
                    null_beta = min(beta, alpha + 1)
                else:
                    null_alpha = max(alpha, beta - 1)
                    null_beta = beta
                candidate = child_value(null_alpha - delta, null_beta - delta)
                if alpha < candidate < beta:
                    stats.pvs_researches += 1
                    candidate = child_value(alpha - delta, beta - delta)
            else:
                candidate = child_value(alpha - delta, beta - delta) if use_pruning else child_value(-math.inf, math.inf)

            if maximizing:
                if candidate > best:
                    best, best_target = candidate, target
                alpha = max(alpha, best)
            else:
                if candidate < best:
                    best, best_target = candidate, target
                beta = min(beta, best)
            if use_pruning and alpha >= beta:
                stats.pruned_children += len(move_list) - index - 1
                break

        result = int(best)
        if use_tt:
            if not use_pruning:
                bound = "EXACT"
            elif result <= original_alpha:
                bound = "UPPER"
            elif result >= original_beta:
                bound = "LOWER"
            else:
                bound = "EXACT"
            table[key] = TTEntry(result, bound, best_target)
            stats.tt_stores += 1
        return result

    root_moves = [(target, gain_at(start_a, target)) for target in names]
    started_order = time.perf_counter_ns()
    if root_order == "greedy":
        root_moves.sort(key=lambda action: (-action[1], action[0]))
    stats.ordering_ns += time.perf_counter_ns() - started_order
    best_value = -math.inf
    best_target: Optional[str] = None
    alpha, beta = -math.inf, math.inf
    for index, (target, gain) in enumerate(root_moves):
        next_remaining = tuple(item for item in names if item != target)
        delta = gain
        before = stats.calls
        next_value = delta + visit(
            target, start_b, next_remaining, False, depth - 1,
            alpha - delta if use_pruning else -math.inf,
            beta - delta if use_pruning else math.inf,
        )
        if root_trace is not None:
            root_trace.append(dict(target=target, gain=gain, calls=stats.calls - before,
                                   alpha_in=None if not use_pruning or alpha == -math.inf else int(alpha),
                                   returned=next_value,
                                   bound="UPPER" if use_pruning and next_value <= alpha else "EXACT"))
        if next_value > best_value:
            best_value, best_target = next_value, target
        alpha = max(alpha, best_value)
        if use_pruning and alpha >= beta:
            stats.pruned_children += len(root_moves) - index - 1
            break
    if best_value == -math.inf:
        return VariantResult(None, 0, stats)
    return VariantResult(best_target, int(best_value), stats)


def extension_scenario(count: int) -> tuple[list[str], dict[str, int], dict[str, dict[str, Optional[int]]]]:
    """在题目地图上增加价值固定的可达宝藏，构成 4/6/8 点的扩展规模。"""
    extra_positions = [(1, 0), (5, 6), (4, 0), (2, 6)]
    extra_values = [4, 5, 3, 6]
    names = list(TREASURE_NAMES)
    values = dict(TREASURE_VALUES)
    locations = dict(LOCATIONS)
    for offset, (position, value) in enumerate(zip(extra_positions, extra_values), start=5):
        name = f"T{offset}"
        names.append(name)
        values[name] = value
        locations[name] = position
    if count not in (4, 6, 8):
        raise ValueError("supported extension sizes are 4, 6 and 8 targets")
    names = names[:count]
    labels = ["A", "B", *names]
    distances: dict[str, dict[str, Optional[int]]] = {}
    for source in labels:
        distances[source] = {}
        for target in labels:
            result = astar(TREASURE_GRID, locations[source], locations[target], manhattan)
            distances[source][target] = result.cost
    return names, {name: values[name] for name in names}, distances
