# Contemporary AI Lab 02 ? Search Algorithms

This project implements A*, Minimax, and Alpha-Beta for maze search, weighted terrain, game-tree pruning, and competitive treasure allocation. It includes reproducible comparison experiments, raw result records, and tests.

## Project structure

~~~text
Project2/
??? main.py                         sample entry point and base experiments
??? requirements.txt                Python 3.10+ standard-library runtime
??? selected_search.py              selected treasure-search variant
??? src/search/                     A*, Minimax, Alpha-Beta, and state search
??? tests/                          functional, boundary, cache, and order tests
??? experiments/                    collection, summaries, plots, and data replays
??? results/                        raw records, verification data, and outputs
??? README.md                       commands, conventions, and results
~~~

## Quick start

Run the following commands from the Project2 directory.

~~~powershell
python main.py
python -m unittest discover -s tests -v
python -m experiments.research build
python -m experiments.replay
~~~

The four sample problems return a shortest path of 7 steps, a minimum weighted cost of 7, a game-tree root value of 5, and treasure decisions T2 = ?1 at H=2 and T3 = 3 at H=4. The 21 tests cover no-solution cases, zero-cost cells, random grids and trees, directed-cost games, cache reuse, and layered move ordering. Base outputs are in [results/base](results/base/) and verified sample timings are in [results/sample_comparison_verified/summary.csv](results/sample_comparison_verified/summary.csv).

## Four extension studies

| Study | Main finding | Records |
|---|---|---|
| Heuristic and tie-break comparison | On the open grid, keeping Manhattan distance and changing FIFO to smaller-h-first reduced expansions from 960 to 60. | [tie_break.csv](results/research/tie_break.csv) |
| Future-value cache and search depth | Pairwise speedups for 12 layouts were 0.886, 0.982, and 1.302 at H=4, 6, and 8. The H=6 interval crossed 1. | [heldout.csv](results/research/heldout.csv), [heldout_comparison.csv](results/research/heldout_comparison.csv), [cache_move_order.csv](results/research/cache_move_order.csv) |
| Exact values and bounds in the transposition table | With bound entries only, the eight-treasure median call count fell from 2,322 to 1,357. | [cache_ablation.csv](results/research/cache_ablation.csv), [ablation_raw.csv](results/followup/ablation_raw.csv) |
| Immediate-gain move ordering | A 20,736-case value sweep was followed by separate root and internal ordering tests. The counterexample used 41, 44, 41, and 47 calls for the four configurations. | [value_grid.csv](results/followup/value_grid.csv), [ordering_factorial.csv](results/research/ordering_factorial.csv), [ordering_traces.json](results/research/ordering_traces.json) |

`python -m experiments.research build` rebuilds verification outputs from the saved records without timing again. The source-record hashes are in [results/research/summary.json](results/research/summary.json). [experiments/replay.py](experiments/replay.py) replays cache windows, future-value calculations, counterexamples, and paired statistics.

## Re-running experiments

The following commands write new data under `results_reproduced/`. Timing depends on hardware and system load.

~~~powershell
python -m experiments.run_path_experiments --studies tie_break --warmups 3 --repeats 21
python -m experiments.run_followup --studies heldout ablation values --methods primary --warmups 2 --repeats 11
python -m experiments.ordering_study
python -m experiments.cache_move_order
~~~

## Core interfaces

The main functions are `solve_maze`, `solve_weighted`, `solve_tree`, and `treasure_search`. The maze solver returns a path including both endpoints and returns `[]` when no path exists. The weighted solver returns the minimum cost and `?1` when no solution exists. The tree solver accepts a `TreeNode` or the problem JSON format. The treasure solver returns `best_target`, `best_value`, and statistics.

The implementation uses the following conventions.

- Grid neighbors are visited in the order up, left, right, down. A* sorts by `f = g + h` and supports FIFO and smaller-h-first tie breaks.
- Entering the weighted-grid goal costs zero. The safe lower bound is `m ? max(D ? 1, 0)`, where `m` is the minimum non-goal entry cost and `D` is Manhattan distance.
- Treasure evaluation is A's score minus B's score. A move contributes `Vi ? d(position, Ti)`. Future-value caching distinguishes `EXACT`, `LOWER`, and `UPPER` entries.
- `expanded` counts scanned grid nodes. Game `calls` includes roots, leaves, and cache hits. Paired speedups and median timings are reported separately.

## Directory notes

~~~text
src/search/                     core algorithms
experiments/                    experiment entry points and replay tools
results/base/                   required-task outputs
results/research/               verified extension records
results/followup/               follow-up records and counterexamples
results_reproduced/             outputs from local reruns, ignored by Git
tests/                          automated checks
~~~

All source code, experiment records, and test files are submitted in this repository. The formatted experiment report is kept in the parent A2 directory and is intentionally excluded from the repository.
