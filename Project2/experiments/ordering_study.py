"""分别改变根层和内部层的访问顺序，并与累计分差参考实现核对。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments._paths import REPRODUCED, source_hashes
from experiments.run_extensions import write_csv
from src.search.variants import extension_scenario, search_variant

CASES = {
    "course": (9, 6, 7, 7),
    "counterexample": (11, 5, 1, 10),
    "value044": (18, 15, 3, 20),
}


def reference_search(names, values, distances, depth, root_order, internal_order):
    """直接累计整局分差，不复用被测算法的未来值、缓存或窗口平移。"""
    calls = 0
    trace = []

    def visit(a, b, remaining, score, ply, alpha, beta):
        nonlocal calls
        calls += 1
        if ply == depth or not remaining:
            return score
        maximizing = ply % 2 == 0
        actor = a if maximizing else b
        order = root_order if ply == 0 else internal_order
        moves = list(remaining)
        if order == "greedy":
            moves.sort(key=lambda target: (distances[actor][target] - values[target], target))
        best = -math.inf if maximizing else math.inf
        for target in moves:
            before = calls
            gain = values[target] - distances[actor][target]
            child = visit(target if maximizing else a, b if maximizing else target,
                          tuple(t for t in remaining if t != target),
                          score + (gain if maximizing else -gain), ply + 1, alpha, beta)
            if ply == 0:
                trace.append(dict(target=target, calls=calls-before, returned=child))
            if maximizing:
                best = max(best, child)
                alpha = max(alpha, best)
            else:
                best = min(best, child)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return int(best)

    value = visit("A", "B", tuple(names), 0, 0, -math.inf, math.inf)
    return value, calls, trace


def collect():
    names, _, distances = extension_scenario(4)
    rows, traces = [], {}
    for case, amounts in CASES.items():
        values = dict(zip(names, amounts))
        exact_value, _, _ = reference_search(names, values, distances, 4, "input", "input")
        traces[case] = {}
        for root_order, internal_order in (
            ("input", "input"), ("greedy", "input"),
            ("input", "greedy"), ("greedy", "greedy"),
        ):
            reference, calls, reference_trace = reference_search(
                names, values, distances, 4, root_order, internal_order)
            trace = []
            result = search_variant(names, values, distances, 4, "Alpha-Beta",
                                    root_order=root_order, internal_order=internal_order,
                                    root_trace=trace)
            if (result.best_value, result.stats.calls) != (reference, calls) or reference != exact_value:
                raise AssertionError((case, root_order, internal_order, result, reference, calls))
            if [(r["target"], r["calls"], r["returned"]) for r in trace] != [
                    (r["target"], r["calls"], r["returned"]) for r in reference_trace]:
                raise AssertionError("root traces disagree")
            row = dict(case=case, **values, depth=4, root_order=root_order,
                       internal_order=internal_order, best_target=result.best_target,
                       value=result.best_value, calls=result.stats.calls,
                       **{r["target"]+"_calls": r["calls"] for r in trace})
            rows.append(row)
            traces[case][root_order+"/"+internal_order] = trace
    return rows, traces


def write_study(output):
    output.mkdir(parents=True, exist_ok=True)
    rows, traces = collect()
    write_csv(output/"ordering_factorial.csv", rows)
    (output/"ordering_traces.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"ordering_metadata.json").write_text(json.dumps(dict(
        design="2x2 root/internal ordering, fixed label ties, H=4, TT and PVS disabled",
        timing=False, reference="accumulated-score alpha-beta with full-window root",
        source_hashes=source_hashes(Path(__file__), Path(__file__).parents[1]/"src/search/variants.py"),
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPRODUCED/"research")
    write_study(parser.parse_args().output)
