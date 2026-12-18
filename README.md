# 当代人工智能实验二 · 搜索算法

实现 A*、Minimax 和 Alpha-Beta，完成迷宫寻路、加权地形、博弈树求值和宝藏分配。对照实验覆盖 A* 启发函数与同分规则、双向 BFS、同终点批量查询，以及宝藏博弈的行动排序、置换表和 PVS。

## 目录结构

```text
submission/
├── main.py                         # 四题样例与基础对照入口
├── selected_search.py              # 调用实测入选的宝藏搜索变体
├── requirements.txt
├── src/search/
│   ├── grid_search.py              # 四邻域网格与通用 A*
│   ├── question1.py                # 迷宫寻路、BFS 与双向 BFS
│   ├── question2.py                # 加权地形、安全下界与同终点查询
│   ├── question3.py                # 博弈树、Minimax 与 Alpha-Beta
│   ├── question4.py                # 距离矩阵与宝藏博弈
│   ├── path_search.py              # 寻路拓展接口
│   └── variants.py                 # 排序、置换表与 PVS 变体
├── tests/
│   ├── test_search_lab.py          # 样例、边界条件与独立求解对照
│   └── test_followup.py            # 新布局、缓存策略、访问窗口与并列首步
├── experiments/
│   ├── search_experiments.py        # 基础对照实验与图表
│   ├── measure_samples.py           # 两道寻路题的样例配对计时
│   ├── run_path_experiments.py      # 寻路拓展实验
│   ├── run_extensions.py            # 博弈变体对照与选型
│   ├── run_followup.py              # 新布局复测、缓存消融与价值扫描
│   ├── summarize_followup.py        # 从逐轮记录核验统计并绘制图 11–13
│   ├── draw_maze_process.py         # 迷宫搜索过程图与逐步演示
│   └── draw_weighted_cost.py        # 加权路径费用累计图
└── results/                        # 随附的实验记录、图表与入选配置
```

## 环境与安装

使用 Python 3.10 或更新版本。求解、测试、计时和 SVG 绘图均使用标准库，可直接运行。各批次的运行环境和参数见对应的 `metadata.json`。

## 快速运行

在 `submission/` 目录执行。

```powershell
python main.py
python -m unittest discover -s tests -v
python selected_search.py --targets 4 --depth 4
```

也可用 `python -m src.search.question1` 单独运行题一，其余题把模块名末尾的数字改成 `2`、`3` 或 `4`。各题样例输入内置于对应模块。

## 任务与代码对应

| 任务 | 算法与状态 | 实现入口 | 实验记录 |
| --- | --- | --- | --- |
| 1. 迷宫寻路 | 四邻域、单位步长、曼哈顿距离 | [question1.py](src/search/question1.py) 的 `solve_maze` | [A* 同分规则](results/path_extensions/astar_tie_break.svg)、[BFS 对照](results/path_extensions/bidirectional_bfs.svg) |
| 2. 加权地形 | 按进入格计费、免费终点、安全启发下界 | [question2.py](src/search/question2.py) 的 `solve_weighted` | [加权与零费用场景](results/base/astar_comparison.csv)、[同终点批量查询](results/path_extensions/same_goal_batch.svg) |
| 3. 博弈树 | MAX／MIN 回传、Alpha-Beta 窗口、正序与逆序 | [question3.py](src/search/question3.py) 的 `solve_tree` | [访问顺序对照](results/base/tree_order_comparison.csv)、[剪枝轨迹](results/base/tree_pruning_trace.csv) |
| 4. 宝藏分配 | 关键点距离、双方位置、剩余宝藏和行动深度 | [question4.py](src/search/question4.py) 的 `treasure_search` | [各首步精确值](results/base/treasure_root_details.csv)、[变体汇总](results/extensions/variant_summary.csv) |

```python
from src.search.question1 import MAZE_SAMPLE, solve_maze
from src.search.question2 import WEIGHTED_SAMPLE, solve_weighted
from src.search.question3 import sample_tree, solve_tree
from src.search.question4 import treasure_distance_matrix, treasure_search

path = solve_maze((0, 0), (3, 4), MAZE_SAMPLE)
cost = solve_weighted((0, 0), (4, 4), WEIGHTED_SAMPLE)
value = solve_tree(sample_tree())
move = treasure_search(treasure_distance_matrix(), 4, use_alpha_beta=True)
```

`solve_maze` 返回含起终点的坐标路径，无解返回 `[]`。`solve_weighted` 返回最小费用，无解返回 `-1`。`solve_tree` 接受树节点或字典，返回根值。`treasure_search` 的结果包含 `best_target`、`best_value` 和 `stats`。

## 输出文件

| 文件或目录 | 内容 |
| --- | --- |
| [results/base/](results/base/) | 基础对照数据、距离矩阵、剪枝轨迹和结果索引 |
| [results/sample_comparison_verified/](results/sample_comparison_verified/) | 寻路样例的配对计时、汇总和元数据，初次测量见 [sample_comparison/](results/sample_comparison/) |
| [results/path_extensions/](results/path_extensions/) | 寻路拓展的场景定义、逐轮记录、汇总和图 |
| [extensions/raw_rounds.csv](results/extensions/raw_rounds.csv) | 各场景、批次、轮次和算法的逐次计时与节点统计 |
| [extensions/variant_rounds.csv](results/extensions/variant_rounds.csv) 与 [extensions/variant_summary.csv](results/extensions/variant_summary.csv) | 分场景结果与综合排名，分批排名见 [batch_summary.csv](results/extensions/batch_summary.csv) |
| [extensions/selected_config.json](results/extensions/selected_config.json) | `selected_search.py` 默认读取的入选配置 |
| [results/maze_process/](results/maze_process/) 与 [results/weighted_cost/](results/weighted_cost/) | 迷宫搜索轨迹、加权费用明细与对应图表 |
| [results/followup/](results/followup/) | 12 个新布局、两组缓存消融、T3 价值扫描与四宝藏价值穷举 |

## 实验设计与命令

| 实验组 | 默认设计 | 每组预热／正式轮数 |
| --- | --- | --- |
| 基础对照 | 四种地图对照零启发与可采纳启发，另测两棵博弈树的访问顺序及宝藏题 H=2、H=4 | 2／15 |
| 样例计时 | 在迷宫与加权地形的官方样例上，对照零启发和各自的默认启发 | 2／15 |
| 寻路拓展 | 同分规则消融、单向与双向 BFS，以及逐起点 A* 与一次反向 Dijkstra | 3／21 |
| 博弈变体 | 4／6／8 个宝藏的五个场景，比较两个基线与五种优化变体 | 每批 3／25，共 3 批 |
| 独立布局与缓存消融 | 同一批 12 个布局，独立计时寻路、八宝藏三种深度、六与八宝藏完整搜索 | 2／11 |
| 价值变化 | 原图 T3 面值 0 至 20，另穷举四个宝藏面值均为 1 至 12 的组合 | 只记录分差和调用次数 |

```powershell
python main.py experiments --repeats 15 --warmups 2
python -m experiments.measure_samples --repeats 15 --warmups 2
python -m experiments.run_path_experiments --repeats 21 --warmups 3
python -m experiments.run_extensions --batches 3 --repeats 25 --warmups 3
python -m experiments.run_followup --warmups 2 --repeats 11
python -m experiments.summarize_followup
python -m experiments.draw_maze_process
python -m experiments.draw_weighted_cost
```

重跑默认写入 `results_reproduced/`，可用 `--output` 指定位置。用 `python selected_search.py --targets 4 --depth 4 --results results_reproduced/extensions` 调用重跑选出的变体。两项过程绘图读取随包保存的样例路径图并生成 SVG，高清 PNG 随原始结果提供。

## V5 补充实验的复现与核验

重新采集时，依次执行上面的 `run_followup` 和 `summarize_followup`。指定其他输出目录时，两个命令分别用 `--output` 和 `--input` 指向同一目录。只核验随附数据并重建该目录的汇总与图 11–13，可直接运行下列命令，原始计时记录保持不变。

```powershell
python -m experiments.summarize_followup --input results/followup
```

- **7.6 跨地图复测**　[地图、位置与距离](results/followup/cases.json) 由固定种子 20261218 至 20261229 生成。[博弈逐轮计时](results/followup/heldout_raw.csv) 以纯收益排序为基准，逐轮相除后取几何平均。图中每个点对应一个布局，区间在三类地图内分层重采样 5,000 次。[同终点查询](results/followup/paths_raw.csv) 按各布局的耗时中位数统计胜出次数。
- **7.7 置换表消融**　[五组记录](results/followup/ablation_raw.csv) 中所有方法都关闭缓存行动优先。`off` 不使用表，`write_only` 仍查表和写表但忽略命中。`exact`、`bounds`、`all` 分别允许读取精确值、上下界和全部类型，统一与同批次的无表组比较。
- **7.8 价值扫描与反例**　从[原题距离矩阵](results/base/treasure_distance_matrix.csv) 独立枚举行动序列，核对 [42 组 T3 扫描](results/followup/t3_sweep.csv) 和 [20,736 组面值组合](results/followup/value_grid.csv) 的四个首步分差、最优集合及两种顺序的调用次数。[反例记录](results/followup/counterexample.json) 中的 `returned` 可能只是上界，精确分差见 `U_T1` 至 `U_T4`。

[统计汇总](results/followup/summary.json) 中的 `heldout_speedup` 给三个深度相同权重。[采集参数](results/followup/metadata.json) 记录预热、轮数和本批次源文件哈希。

## 算法约定

- 网格坐标从 0 开始，邻居顺序为上、左、右、下。A* 的首排序键为 `f`，同分时默认优先较小的 `h`，也可设为 `fifo`。
- 题二进入终点免费，起点初始费用为 0。安全下界为 `c_min × max(Manhattan − 1, 0)`，其中 `c_min` 为非终点可通行格的最小进入费用。有零费用普通格时，下界退化为 0。
- 同终点批量查询可从终点做一次反向 Dijkstra。反向边收取对应正向边的进入费用，以复用距离并恢复每个起点的路径。
- 宝藏题每层计一次行动，按 A 的累计收益减 B 的累计收益求值。每次取宝的净收益为面值减最小移动费用。收益排序只改变访问次序，双方均优先尝试各自净收益较高的行动。
- 变体缓存未来最优分差，并区分精确值、下界和上界。PVS 对后续候选先用窄窗口探测，需要时重新搜索。

## 统计与计时

A* 的 `expanded` 统计实际扫描后继的节点，终点只出队。宝藏博弈的 `calls` 包括根和叶，置换表命中的递归调用也计入。 `pruned_children` 统计直接跳过的子分支数。

耗时使用 `perf_counter_ns` 采集，汇总使用中位数和四分位距。批量寻路计入准备、搜索和路径恢复。宝藏变体计入行动生成、排序、递归和新建置换表的维护，距离矩阵预计算在计时范围之外。变体按每轮与 Minimax 的配对加速比几何平均选型，收益差必须一致。

随附的 `results/` 保留原始采集批次。原元数据中的源码哈希对应采集时的文件，复跑会记录整理后使用的源码哈希。实际耗时随机器和负载变化。

## 测试范围与预期结果

现有 19 项测试覆盖官方样例、无解、零费用、随机地图、博弈树、缓存读取策略与等值首步，并用 Bellman–Ford 或穷举验证求解结果。

| 任务 | 官方样例预期 |
| --- | --- |
| 1. 迷宫寻路 | 最短路径 7 步，共 8 个坐标 |
| 2. 加权地形 | 最小总代价 7 |
| 3. 博弈树 | 根值 5 |
| 4. 宝藏分配，H=2 | 首步 T2，收益差 −1 |
| 4. 宝藏分配，H=4 | 首步 T3，收益差 +3 |

## 图表索引

| 图表 | 内容 |
| --- | --- |
| [基础结果索引](results/base/index.html) | 样例路径、A* 启发函数、博弈树顺序与宝藏博弈对照 |
| [迷宫九阶段图](results/maze_process/maze_search_process.png) · [逐步演示](results/maze_process/maze_search_animation.html) | A* 的扩展顺序与最终路径形成过程 |
| [加权费用累计图](results/weighted_cost/weighted_cost_accumulation.png) | 逐格费用与进入终点免费的表现 |
| [Alpha-Beta 剪枝图](results/base/tree_alpha_beta_trace.svg) | 界限更新、数值回传与被剪分支 |
| [博弈变体结果索引](results/extensions/index.html) | 综合加速比、递归调用数与五个场景的耗时 |
| [跨图复测](results/followup/heldout.svg) · [缓存消融](results/followup/ablation.svg) · [价值扫描](results/followup/sweep.svg) | 报告图 11–13 |
