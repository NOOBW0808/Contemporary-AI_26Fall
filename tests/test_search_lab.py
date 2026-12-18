"""独立最短路与穷举对照。"""

import itertools
import math
import random
import unittest

import main as lab
from src.search import variants as variant_lab
from experiments.draw_maze_process import record_search
from src.search.path_search import bfs, bidirectional_bfs, repeated_astar, reverse_dijkstra
from experiments.run_path_experiments import check_route


def bellman_ford(grid, start, goal):
    """通过全边松弛求真值，与 A* 的堆和启发逻辑独立。"""
    vertices = [(r, c) for r, row in enumerate(grid) for c, cost in enumerate(row) if cost is not None]
    distance = {point: math.inf for point in vertices}
    if start not in distance or goal not in distance:
        return None
    distance[start] = 0
    for _ in range(len(vertices) - 1):
        changed = False
        for r, c in vertices:
            for neighbor in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if neighbor not in distance:
                    continue
                nr, nc = neighbor
                candidate = distance[(r, c)] + grid[nr][nc]
                if candidate < distance[neighbor]:
                    distance[neighbor] = candidate
                    changed = True
        if not changed:
            break
    return None if math.isinf(distance[goal]) else distance[goal]


def exhaustive_game_values(distances, depth):
    """枚举所有行动序列，按层聚合值；不使用被测搜索函数。"""
    values = {}
    for line in itertools.permutations(lab.TREASURE_NAMES, depth):
        a, b, utility = "A", "B", 0
        for ply, target in enumerate(line):
            actor_position = a if ply % 2 == 0 else b
            gain = lab.TREASURE_VALUES[target] - distances[actor_position][target]
            utility += gain if ply % 2 == 0 else -gain
            if ply % 2 == 0:
                a = target
            else:
                b = target
        values[line] = utility
    roots = {}
    for ply in range(depth - 1, -1, -1):
        grouped = {}
        for line, value in values.items():
            grouped.setdefault(line[:-1], []).append(value)
        if ply == 1:
            roots = {prefix[0]: min(children) for prefix, children in grouped.items()}
        values = {prefix: (max(children) if ply % 2 == 0 else min(children)) for prefix, children in grouped.items()}
    return values[()], roots


class SearchCorrectnessTests(unittest.TestCase):
    def test_maze_process_replays_public_astar(self):
        metadata, frames = record_search()
        self.assertEqual([frame["stage"] for frame in frames], list(range(9)))
        self.assertEqual([frame["stats"]["expanded"] for frame in frames], [*range(8), 7])
        self.assertEqual([frame["current"] for frame in frames[1:]], metadata["path"])
        self.assertTrue(frames[-1]["final"])
        self.assertEqual(frames[-1]["parent_chain"], metadata["path"])

    def test_maze_tie_break_and_bidirectional_against_bfs(self):
        rng = random.Random(271)
        for _ in range(120):
            grid = [[None if rng.random() < 0.26 else 1 for _ in range(9)] for _ in range(7)]
            start, goal = (rng.randrange(7), rng.randrange(9)), (rng.randrange(7), rng.randrange(9))
            reference = bfs(grid, start, goal)
            for result in (
                bidirectional_bfs(grid, start, goal),
                lab.astar(grid, start, goal, lab.manhattan, tie_break="fifo"),
                lab.astar(grid, start, goal, lab.manhattan, tie_break="small_h"),
            ):
                check_route(grid, start, goal, result.path, result.cost, reference.cost)
        self.assertEqual(bidirectional_bfs([[1]], (0, 0), (0, 0)).path, [(0, 0)])

    def test_batch_paths_against_bellman_ford(self):
        rng = random.Random(915)
        goal = (3, 4)
        for _ in range(24):
            grid = [[None if rng.random() < 0.22 else rng.randrange(8) for _ in range(5)] for _ in range(4)]
            grid[3][4] = 0
            starts = [(r, c) for r in range(4) for c in range(5)] + [goal, (-1, 0)]
            costs = [bellman_ford(grid, start, goal) for start in starts]
            for batch in (repeated_astar(grid, starts, goal), reverse_dijkstra(grid, starts, goal)):
                self.assertEqual(len(batch.routes), len(starts))
                for start, (path, cost), expected in zip(starts, batch.routes, costs):
                    check_route(grid, start, goal, path, cost, expected)
        self.assertEqual(reverse_dijkstra([[8, 1, 0]], [(0, 0)], (0, 2)).routes,
                         [([(0, 0), (0, 1), (0, 2)], 1)])
        self.assertEqual(reverse_dijkstra([[1]], [], (0, 0)).routes, [])

    def test_official_examples(self):
        maze, weighted = lab.sample_astar_results()
        self.assertEqual(maze.cost, 7)
        self.assertEqual(len(maze.path), 8)
        self.assertEqual(weighted.cost, 7)
        self.assertEqual(lab.solve_maze((0, 0), (3, 4), lab.MAZE_SAMPLE), maze.path)
        self.assertEqual(lab.solve_weighted((0, 0), (4, 4), lab.WEIGHTED_SAMPLE), 7)
        self.assertEqual(lab.solve_tree(lab.sample_tree()), 5)
        distances = lab.treasure_distance_matrix()
        for depth, target, value in ((2, "T2", -1), (4, "T3", 3)):
            for pruning in (False, True):
                for order in ("input", "reverse", "greedy"):
                    result = lab.treasure_search(distances, depth, use_alpha_beta=pruning, order=order)
                    self.assertEqual((result.best_target, result.best_value), (target, value))

    def test_no_path_and_same_start_goal(self):
        self.assertEqual(lab.solve_maze((0, 0), (0, 2), ["SXE"]), [])
        self.assertEqual(lab.solve_weighted((0, 0), (0, 2), ["SXE"]), -1)
        self.assertEqual(lab.solve_maze((0, 0), (0, 0), ["S"]), [(0, 0)])
        self.assertEqual(lab.solve_weighted((0, 0), (0, 0), [[1]]), 0)
        self.assertEqual(lab.astar([[None]], (0, 0), (0, 0)).path, [])

    def test_free_goal_lower_bound(self):
        grid = [[1, 0]]
        h = lab.weighted_safe_heuristic(grid, (0, 1))
        self.assertEqual(h((0, 0), (0, 1)), 0)
        self.assertEqual(lab.astar(grid, (0, 0), (0, 1), h).cost, 0)
        self.assertGreater(lab.manhattan((0, 0), (0, 1)), 0)

    def test_weighted_astar_against_bellman_ford(self):
        rng = random.Random(7319)
        for _ in range(60):
            grid = [[None if rng.random() < 0.22 else rng.randrange(6) for _ in range(6)] for _ in range(5)]
            grid[0][0], grid[-1][-1] = 1, 0
            goal = (4, 5)
            h = lab.weighted_safe_heuristic(grid, goal)
            expected = bellman_ford(grid, (0, 0), goal)
            for heuristic in (h, lab.zero_heuristic):
                result = lab.astar(grid, (0, 0), goal, heuristic)
                self.assertEqual(result.cost, expected)
                if result.cost is None:
                    self.assertEqual(result.path, [])
                    continue
                self.assertEqual(result.path[0], (0, 0))
                self.assertEqual(result.path[-1], goal)
                self.assertEqual(sum(grid[r][c] for r, c in result.path[1:]), expected)
                self.assertTrue(all(lab.manhattan(a, b) == 1 for a, b in zip(result.path, result.path[1:])))
            for r, row in enumerate(grid):
                for c, cost in enumerate(row):
                    if cost is not None:
                        truth = bellman_ford(grid, (r, c), goal)
                        if truth is not None:
                            self.assertLessEqual(h((r, c), goal), truth)

    def test_random_trees_and_ordering(self):
        rng = random.Random(913)

        def make(depth):
            return lab.TreeNode(value=rng.randrange(-20, 21)) if depth == 0 else lab.TreeNode(children=[make(depth - 1) for _ in range(rng.randint(1, 4))])

        def reference(node, maximizing):
            if node.value is not None:
                return node.value
            values = [reference(child, not maximizing) for child in node.children]
            return max(values) if maximizing else min(values)

        for _ in range(60):
            tree = make(4)
            expected = reference(tree, True)
            for order in ("forward", "reverse"):
                full_value, full_stats = lab.minimax_tree(tree, order)
                pruned_value, pruned_stats = lab.alpha_beta_tree(tree, order)
                self.assertEqual((full_value, pruned_value), (expected, expected))
                self.assertLessEqual(pruned_stats.calls, full_stats.calls)

    def test_distance_matrix_all_pairs(self):
        distances = lab.treasure_distance_matrix()
        for source, start in lab.LOCATIONS.items():
            for target, goal in lab.LOCATIONS.items():
                self.assertEqual(distances[source][target], bellman_ford(lab.TREASURE_GRID, start, goal))

    def test_treasure_against_all_action_sequences(self):
        distances = lab.treasure_distance_matrix()
        for depth in (1, 2, 3, 4):
            expected, _ = exhaustive_game_values(distances, depth)
            for pruning in (False, True):
                for order in ("input", "reverse", "greedy"):
                    result = lab.treasure_search(distances, depth, use_alpha_beta=pruning, order=order)
                    self.assertEqual(result.best_value, expected)
        for depth in (2, 4):
            _, roots = exhaustive_game_values(distances, depth)
            details = lab.treasure_root_details(distances, depth)
            self.assertEqual({row["first_target"]: row["exact_value"] for row in details}, roots)



    def test_all_extension_variants_match_minimax(self):
        variants = [*variant_lab.BASELINES, *variant_lab.VARIANTS]
        for treasure_count, depth in ((4, 4), (6, 4), (6, 6), (8, 6), (8, 8)):
            names, values, distances = variant_lab.extension_scenario(treasure_count)
            baseline = variant_lab.search_variant(names, values, distances, depth, "Minimax")
            for name in variants:
                result = variant_lab.search_variant(names, values, distances, depth, name)
                self.assertEqual((result.best_target, result.best_value), (baseline.best_target, baseline.best_value), (treasure_count, depth, name))

    def test_incremental_transposition_key_is_score_independent(self):
        names, values, distances = variant_lab.extension_scenario(8)
        result = variant_lab.search_variant(names, values, distances, 8, "收益排序+置换表")
        self.assertGreater(result.stats.tt_hits, 0)
        self.assertGreater(result.stats.tt_stores, 0)
        no_tt = variant_lab.search_variant(names, values, distances, 8, "收益排序 Alpha-Beta")
        self.assertEqual(result.best_value, no_tt.best_value)
        self.assertLessEqual(result.stats.calls, no_tt.stats.calls)

    def test_json_tree_and_invalid_costs(self):
        self.assertEqual(lab.solve_tree({"tree_structure": {"is_maximizing_player": True, "children": [{"value": -3}, {"value": 4}]}}), 4)
        with self.assertRaises(ValueError):
            lab.tree_from_dict({"is_maximizing_player": False, "value": 4})
        with self.assertRaises(ValueError):
            lab.astar([[1, -2]], (0, 0), (0, 1))

    def test_random_games_against_score_accumulating_exhaustive_search(self):
        """随机有向费用和负收益，独立以累计分差穷举，覆盖窄窗及置换表。"""
        rng = random.Random(281917)
        for _ in range(40):
            count = rng.randrange(2, 8)
            names = [f'T{i}' for i in range(count)]
            labels = ['A', 'B', *names]
            values = {name: rng.randrange(-5, 16) for name in names}
            distances = {a: {b: 0 if a == b else rng.randrange(0, 13) for b in labels} for a in labels}
            depth = rng.randrange(1, count + 1)

            def exact(a, b, remaining, score, ply):
                if ply == depth:
                    return score
                maximizing = ply % 2 == 0
                outcomes = []
                for target in remaining:
                    gain = values[target] - distances[a if maximizing else b][target]
                    outcomes.append(exact(target if maximizing else a, b if maximizing else target,
                                          [t for t in remaining if t != target],
                                          score + (gain if maximizing else -gain), ply + 1))
                return (max if maximizing else min)(outcomes)

            root_values = {target: exact(target, 'B', [t for t in names if t != target],
                                         values[target] - distances['A'][target], 1) for target in names}
            expected = max(root_values.values())
            for variant in [*variant_lab.BASELINES, *variant_lab.VARIANTS]:
                result = variant_lab.search_variant(names, values, distances, depth, variant)
                self.assertEqual(result.best_value, expected, (variant, names, depth))
                self.assertEqual(root_values[result.best_target], expected)


if __name__ == "__main__":
    unittest.main()
