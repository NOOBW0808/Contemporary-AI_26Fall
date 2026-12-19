"""直接调用实测入选变体。"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

from src.search.variants import VARIANTS, VariantResult, extension_scenario, search_variant

DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "extensions"


def selected_variant(results_dir: Path = DEFAULT_RESULTS) -> str:
    config_path = results_dir / "selected_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到选型结果 {config_path}，请检查 --results 或重跑 experiments.run_extensions")
    name = json.loads(config_path.read_text(encoding="utf-8"))["variant"]
    if name not in VARIANTS:
        raise ValueError(f"选型配置中的变体不受支持：{name}")
    return name


def solve_selected(
    names: Sequence[str], values: dict[str, int],
    distances: dict[str, dict[str, Optional[int]]], depth: int,
    *, start_a: str = "A", start_b: str = "B", results_dir: Path = DEFAULT_RESULTS,
) -> VariantResult:
    """返回未来最优分差；有历史分差 U 时，总值应为 U + best_value。"""
    return search_variant(names, values, distances, depth, selected_variant(results_dir),
                          start_a=start_a, start_b=start_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, choices=(4, 6, 8), default=4)
    parser.add_argument("--depth", type=int, default=4, help="行动层数，0 到宝藏数")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if not 0 <= args.depth <= args.targets:
        parser.error("depth 必须介于 0 和宝藏数之间")
    names, values, distances = extension_scenario(args.targets)
    result = solve_selected(names, values, distances, args.depth, results_dir=args.results)
    print(json.dumps({"variant": selected_variant(args.results), "targets": args.targets,
                      "depth": args.depth, **asdict(result)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
