# 附录实验与历史变体

这些源码、输入和原始结果仍随提交包保存。以下命令在仓库根目录运行，重采集默认写入 results_reproduced/。

## 必做题与基础对照

~~~powershell
python main.py
python -m src.search.question1
python -m src.search.question2
python -m src.search.question3
python -m src.search.question4
python main.py experiments --warmups 2 --repeats 15
python -m experiments.measure_samples --warmups 2 --repeats 15
~~~

[基础结果页](../results/base/index.html)和[样例配对计时](../results/sample_comparison_verified/summary.csv)含路径、费用、矩阵和剪枝轨迹。内置样例位于各题模块。

## 双向 BFS

~~~powershell
python -m experiments.run_path_experiments --studies bidirectional --warmups 3 --repeats 21
~~~

六个场景比较单向 BFS、双向 BFS 和 A*。双向法在内侧开放图省下较多访问，直走廊则没有减少总扩展。对角开放图与无解隔墙图仍可能更慢。[原始汇总](../results/path_extensions/summary.csv)中 experiment=bidirectional 对应本组。

## 同终点批量查询

~~~powershell
python -m experiments.run_path_experiments --studies batch --warmups 3 --repeats 21
python -m experiments.run_followup --studies paths --warmups 2 --repeats 11
~~~

原实验固定 41×41 图，比较附近和分散起点。复测改用 12 个布局，查询数为 1、4、16、32。反向边仍收正向进入目标格的费用，准备与路径恢复均计入。

单次查询时反向法仅在 1/12 张图更快，16 个和 32 个起点时均在 12/12 张图更快。没有细分 4 到 16 之间的查询数，无法给出统一切换点。[逐轮计时](../results/followup/paths_raw.csv)与[原汇总](../results/followup/summary.json)保持不变。

## 历史五场景与 PVS

~~~powershell
python -m experiments.run_extensions --batches 3 --warmups 3 --repeats 25
python selected_search.py --targets 4 --depth 4
python selected_search.py --targets 8 --depth 8
~~~

[历史批次](../results/extensions/index.html)在同一地图上增加宝藏，比较两个基线和五种优化。PVS 在首候选全窗口搜索后，给其余候选窄窗口，需要时重搜。八宝藏 H=6 时，加入 PVS 后调用由 812 降到 780，耗时从 2.5549 升至 2.5742 ms。

selected_search.py 读取 extensions/selected_config.json。该文件只记录原批次的选型，新报告按深度讨论适用条件。

## 完整旧入口

~~~powershell
python -m experiments.run_followup
python -m experiments.summarize_followup
~~~

旧入口默认采集全部七种博弈方法、消融、批量查询和价值扫描。旧汇总需要完整 followup 记录。正文复现请用 experiments.research run，无需附录组。

[42 组价值扫描](../results/followup/t3_sweep.csv)、[20,736 组面值组合](../results/followup/value_grid.csv)与[原反例](../results/followup/counterexample.json)均保留。V6 的分层排序及新源码哈希在 [research/](../results/research/)。

## 函数调用

~~~python
from src.search.question1 import MAZE_SAMPLE, solve_maze
from src.search.question2 import WEIGHTED_SAMPLE, solve_weighted
from src.search.question3 import sample_tree, solve_tree
from src.search.question4 import treasure_distance_matrix, treasure_search
path = solve_maze((0, 0), (3, 4), MAZE_SAMPLE)
cost = solve_weighted((0, 0), (4, 4), WEIGHTED_SAMPLE)
value = solve_tree(sample_tree())
move = treasure_search(treasure_distance_matrix(), 4, use_alpha_beta=True)
~~~
