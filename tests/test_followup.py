"""对照核验消融开关、等值首步和可复现实验输入。"""
import unittest
from itertools import permutations

from experiments.run_followup import ABLATIONS, SEED, make_map, measure_paths, root_values, scan
from src.search.variants import extension_scenario, search_variant


class FollowupTests(unittest.TestCase):
    def test_isolated_cache_reads(self):
        names, values, distances = extension_scenario(6)
        reference = search_variant(names, values, distances, 6, "Minimax")
        results = {}
        for mode, (method, policy) in ABLATIONS.items():
            r = search_variant(names, values, distances, 6, method,
                               tt_policy=policy, tt_move_first=False)
            self.assertEqual((r.best_target, r.best_value), (reference.best_target, reference.best_value))
            stats = results[mode] = r.stats
            self.assertEqual(stats.tt_hits, stats.exact_hits + stats.lower_hits + stats.upper_hits)
            self.assertLessEqual(stats.bound_cutoffs, stats.lower_hits + stats.upper_hits)
        self.assertEqual(results["off"].tt_lookups, 0)
        self.assertEqual(results["off"].calls, results["write_only"].calls)
        self.assertGreater(results["write_only"].tt_stores, 0)
        self.assertEqual(results["write_only"].tt_hits, 0)
        self.assertEqual(results["bounds"].exact_hits, 0)
        self.assertEqual(results["exact"].lower_hits + results["exact"].upper_hits, 0)
        self.assertGreater(results["all"].tt_hits, 0)
        with self.assertRaises(ValueError):
            search_variant(names, values, distances, 6, "Minimax", tt_policy="invalid")

    def test_exact_roots_and_ties(self):
        names, values, distances = extension_scenario(4)
        self.assertEqual(list(root_values(names, values, distances, 2).values()), [-4, -1, -2, -4])
        self.assertEqual(list(root_values(names, values, distances, 4).values()), [-5, 1, 3, -7])
        self.assertEqual(scan(dict(values, T3=6), distances)["optimal"], "T2|T3")
        self.assertEqual(scan(dict(values, T3=7), distances, 2)["optimal"], "T2")
        self.assertEqual(scan(dict(values, T3=8), distances, 2)["optimal"], "T3")

    def test_root_bound_trace(self):
        names, values, distances = extension_scenario(4)
        trace = []
        result = search_variant(names, values, distances, 2, "Alpha-Beta", root_trace=trace)
        self.assertEqual(result.stats.calls, 1 + sum(r["calls"] for r in trace))
        self.assertEqual((trace[-1]["returned"], trace[-1]["bound"]), (-2, "UPPER"))
        self.assertEqual(root_values(names, values, distances, 2)["T4"], -4)

    def test_layout_and_path_rules(self):
        for kind in ("open", "walls", "weighted"):
            case = make_map(kind, SEED)
            self.assertEqual(case, make_map(kind, SEED))
            self.assertEqual(len(set(case["positions"].values())), 10)
            r, c = case["positions"]["B"]
            self.assertEqual(len(measure_paths(case, 0, 3)), 24)
            self.assertEqual(case["grid"][r][c], 1)

    def test_heldout_against_permutation_payoffs(self):
        case = make_map("weighted", SEED + 2)
        names = list(case["values"])[:6]
        d, v = case["distances"], case["values"]
        scores = {}
        for seq in permutations(names):
            totals = [0, 0]
            positions = ["A", "B"]
            for i, target in enumerate(seq):
                side = i % 2
                totals[side] += v[target] - d[positions[side]][target]
                positions[side] = target
            scores[seq] = totals[0] - totals[1]
        for length in range(5, 0, -1):
            reduce = min if length % 2 else max
            scores = {p: reduce(scores[p+(t,)] for t in names if t not in p)
                      for p in permutations(names, length)}
        self.assertEqual(root_values(names, v, d, 6), {p[0]: u for p, u in scores.items()})
