"""检验分层排序开关的正确性、默认兼容性及反例的非可加影响。"""
import random
import unittest

from experiments.ordering_study import collect, reference_search
from src.search.variants import BASELINES, VARIANTS, extension_scenario, search_variant


class OrderingStudyTests(unittest.TestCase):
    def test_factorial_examples_and_traces(self):
        rows, _ = collect()
        for name, expected in {
            "course": [47, 39, 43, 37],
            "counterexample": [41, 44, 41, 47],
            "value044": [41, 41, 43, 43],
        }.items():
            self.assertEqual([r["calls"] for r in rows if r["case"] == name], expected)
        for row in rows:
            self.assertEqual(row["calls"], 1 + sum(row[t+"_calls"] for t in ("T1", "T2", "T3", "T4")))

    def test_override_correctness_and_default_compatibility(self):
        rng = random.Random(20261219)
        for _ in range(12):
            names = [f"T{i}" for i in range(5)]
            values = {t: rng.randrange(-5, 15) for t in names}
            labels = ["A", "B", *names]
            distances = {a: {b: 0 if a == b else rng.randrange(10) for b in labels} for a in labels}
            depth = rng.randrange(1, 6)
            for root in ("input", "greedy"):
                for inner in ("input", "greedy"):
                    reference, _, _ = reference_search(names, values, distances, depth, root, inner)
                    for variant in ("Alpha-Beta", "收益排序+置换表", "排序+置换表+PVS"):
                        result = search_variant(names, values, distances, depth, variant,
                                                root_order=root, internal_order=inner)
                        self.assertEqual(result.best_value, reference)
        names, values, distances = extension_scenario(6)
        for name, config in {**BASELINES, **VARIANTS}.items():
            old = search_variant(names, values, distances, 6, name)
            explicit = search_variant(names, values, distances, 6, name,
                                      root_order=config["ordering"], internal_order=config["ordering"])
            self.assertEqual((old.best_target, old.best_value, old.stats.calls),
                             (explicit.best_target, explicit.best_value, explicit.stats.calls))
        with self.assertRaises(ValueError):
            search_variant(names, values, distances, 6, "Alpha-Beta", root_order="unknown")
