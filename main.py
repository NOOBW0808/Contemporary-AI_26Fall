#!/usr/bin/env python3
"""实验二统一入口，运行课程样例或基础对照实验。"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.search.grid_search import (
    DIRECTIONS, AStarResult, AStarStats, Grid, Heuristic, Position, _astar_search,
    astar, char_grid_to_costs, grid_width, manhattan, valid_cell, zero_heuristic,
)
from src.search.question1 import MAZE_SAMPLE, solve_maze
from src.search.question2 import WEIGHTED_SAMPLE, solve_weighted, weighted_safe_heuristic
from src.search.question3 import (
    GameStats, TreeNode, alpha_beta_tree, minimax_tree, ordered_children,
    ordering_demo_tree, sample_tree, solve_tree, tree_from_dict,
)
from src.search.question4 import (
    LOCATIONS, TREASURE_GRID, TREASURE_NAMES, TREASURE_VALUES, GameResult,
    _action_gain, treasure_distance_matrix, treasure_root_details, treasure_search,
)
from experiments.search_experiments import (
    _grid_path_svg, _html_table, _quartile_interval, _svg_bars, _tree_trace_svg,
    _write_svg, astar_benchmark_cases, benchmark_call, build_dashboard, median_iqr,
    open_grid, random_weighted_grid, run_astar_benchmarks, run_experiments,
    run_treasure_benchmarks, run_tree_order_records, sample_astar_results,
    winding_grid, write_csv, write_distance_csv, zero_cost_corridor,
)
from experiments._paths import REPRODUCED


def run_demo() -> None:
    maze, weighted = sample_astar_results()
    tree_value, _ = alpha_beta_tree(sample_tree())
    distances = treasure_distance_matrix()
    game_h2 = treasure_search(distances, 2, use_alpha_beta=True, order="input")
    game_h4 = treasure_search(distances, 4, use_alpha_beta=True, order="input")
    print("题目一迷宫路径:", maze.path)
    print("题目一路径步数:", maze.cost)
    print("题目二最小总代价:", weighted.cost)
    print("题目三 Alpha-Beta 根值:", tree_value)
    print("题目四 H=2:", {"best_target": game_h2.best_target, "best_value": game_h2.best_value})
    print("题目四 H=4:", {"best_target": game_h4.best_target, "best_value": game_h4.best_value})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实验二搜索算法与对照实验")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("demo", help="打印四类题目的样例结果")
    experiment_parser = subparsers.add_parser("experiments", help="运行对照实验并生成 CSV/SVG/HTML")
    experiment_parser.add_argument("--repeats", type=int, default=15, help="正式计时重复次数")
    experiment_parser.add_argument("--warmups", type=int, default=2, help="计时前预热次数")
    experiment_parser.add_argument("--output", type=Path, default=REPRODUCED / "base")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in (None, "demo"):
        run_demo()
    elif args.command == "experiments":
        if args.repeats < 1 or args.warmups < 0:
            raise SystemExit("repeats 必须至少为 1，warmups 不能为负数")
        run_experiments(args.output, args.repeats, args.warmups)


if __name__ == "__main__":
    main()
