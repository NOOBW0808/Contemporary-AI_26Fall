# 当代人工智能实验二：搜索算法

本项目实现了 A*、Minimax 和 Alpha-Beta 算法，覆盖迷宫搜索、加权地形搜索、博弈树剪枝和竞争式宝藏分配。仓库同时保留可复现实验记录、结果数据和自动化测试。

## 项目结构

```text
Project2/
├── main.py                         示例入口和基础实验
├── requirements.txt                Python 3.10+ 运行环境说明
├── selected_search.py              宝藏搜索的选定变体
├── src/search/                     A*、Minimax、Alpha-Beta 和状态搜索
├── tests/                          功能、边界、缓存和行动顺序测试
├── experiments/                    实验入口、汇总、绘图和数据回放
├── results/                        原始记录、核验数据和输出结果
└── README.md                       使用命令、约定和结果说明
```

## 快速运行

请在 `Project2` 目录下执行以下命令。

```powershell
python main.py
python -m unittest discover -s tests -v
python -m experiments.research build
python -m experiments.replay
```

四个示例问题的结果分别为迷宫最短路径 7 步、加权图最低代价 7、博弈树根节点值 5，以及宝藏问题在 H=2 时选择 T2、分差为 -1，在 H=4 时选择 T3、分差为 3。21 项测试覆盖无解情况、零代价格子、随机网格和随机树、有向代价博弈、缓存复用以及分层行动排序。基础输出位于 [results/base](results/base/)，已核验的示例计时位于 [results/sample_comparison_verified/summary.csv](results/sample_comparison_verified/summary.csv)。

## 四项补充实验

| 实验 | 主要结论 | 记录文件 |
| --- | --- | --- |
| 启发函数与平局打破规则比较 | 在开放网格中保持曼哈顿距离不变，将 FIFO 改为优先较小 h 值后，扩展节点数由 960 降至 60。 | [tie_break.csv](results/research/tie_break.csv) |
| 未来价值缓存与搜索深度 | 12 个布局的成对加速比在 H=4、6、8 时分别为 0.886、0.982 和 1.302，H=6 的区间跨过 1。 | [heldout.csv](results/research/heldout.csv)、[heldout_comparison.csv](results/research/heldout_comparison.csv)、[cache_move_order.csv](results/research/cache_move_order.csv) |
| 置换表中的精确值与界值 | 仅使用界值条目时，八宝藏场景的中位调用次数由 2,322 降至 1,357。 | [cache_ablation.csv](results/research/cache_ablation.csv)、[ablation_raw.csv](results/followup/ablation_raw.csv) |
| 即时收益行动排序 | 20,736 个案例的价值扫描之后，分别进行了根节点和内部节点排序测试。反例的四种配置调用次数为 41、44、41 和 47。 | [value_grid.csv](results/followup/value_grid.csv)、[ordering_factorial.csv](results/research/ordering_factorial.csv)、[ordering_traces.json](results/research/ordering_traces.json) |

执行 `python -m experiments.research build` 可以根据已保存记录重建核验输出，不会重新计时。原始记录哈希保存在 [results/research/summary.json](results/research/summary.json)。[experiments/replay.py](experiments/replay.py) 可以回放缓存窗口、未来价值计算、反例和配对统计。

## 重新运行实验

以下命令会在 `results_reproduced/` 下生成新的数据，计时结果会受到硬件和系统负载影响。

```powershell
python -m experiments.run_path_experiments --studies tie_break --warmups 3 --repeats 21
python -m experiments.run_followup --studies heldout ablation values --methods primary --warmups 2 --repeats 11
python -m experiments.ordering_study
python -m experiments.cache_move_order
```

## 核心接口

主要函数包括 `solve_maze`、`solve_weighted`、`solve_tree` 和 `treasure_search`。迷宫求解器返回包含起点和终点的路径，无路可达时返回 `[]`。加权图求解器返回最低代价，无解时返回 `-1`。博弈树求解器接受 `TreeNode` 或题目 JSON 格式。宝藏求解器返回 `best_target`、`best_value` 和统计信息。

实现采用以下约定。

- 网格邻居的访问顺序为上、左、右、下。A* 使用 `f = g + h` 排序，并支持 FIFO 和优先较小 h 值两种平局打破规则。
- 进入加权网格终点的代价为零。安全下界为 `m × max(D − 1, 0)`，其中 `m` 是非终点进入代价的最小值，`D` 是曼哈顿距离。
- 宝藏评价值为 A 得分减去 B 得分。一次行动的贡献为 `Vi − d(position, Ti)`。未来价值缓存区分 `EXACT`、`LOWER` 和 `UPPER` 条目。
- `expanded` 统计扫描过的网格节点。博弈树的 `calls` 包含根节点、叶节点和缓存命中。配对加速比与中位计时分别报告。

## 目录说明

```text
src/search/                     核心算法
experiments/                    实验入口和回放工具
results/base/                   必做任务输出
results/research/               已核验的补充实验记录
results/followup/               后续记录和反例
results_reproduced/             本地重新运行的输出，已被 Git 忽略
tests/                          自动化测试
```

仓库提交源代码、实验记录、结果数据和测试文件。
