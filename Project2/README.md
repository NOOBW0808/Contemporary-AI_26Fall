# 当代人工智能实验二 · 搜索算法

[正式报告（PDF）](report/report.pdf) · [离线 HTML](report/report.html) · [Markdown 源稿](report/report.md) · [核验记录](report/verification.json)

姓名：王家晔　　学号：10245501407　　班级：2024

项目仓库：[NOOBW0808/Contemporary-AI_26Fall · Project2](https://github.com/NOOBW0808/Contemporary-AI_26Fall/tree/main/Project2)

报告共 5 页、8 章，含 6 张图和 19 张表。第 3–6 章分析四道必做题，第 7 章分析启发函数、未来增量缓存、置换表和行动排序四项拓展实验。HTML 内嵌插图与公式，可单独打开；阅读 Markdown 时请保留同级 [figures 目录](report/figures/)。

## 快速核验

以下命令均在本 README 所在的 submission 目录运行。求解、单元测试与数据核验使用 Python 3.10+ 标准库。

~~~powershell
python main.py
python -m unittest discover -s tests -v
python -m experiments.research build
python report/replay.py
~~~

四题样例分别得到最短 7 步、最低费用 7、根值 5，以及 H=2 选 T2 得 −1、H=4 选 T3 得 3。21 项测试覆盖无解、零费用、随机图、随机树、有向费用博弈、缓存及分层排序。[基础实验](results/base/index.html)与[样例计时](results/sample_comparison_verified/summary.csv)可供核对。

## 四项拓展实验与原始记录

| 章节 | 实验与结论 | 随附记录 |
|---|---|---|
| 7.1 启发函数与同分规则 | 开放图上固定曼哈顿距离，把 FIFO 改为小 h 优先，扩展数从 960 降到 60。 | [交叉对照](results/research/tie_break.csv) |
| 7.2 未来增量缓存与搜索深度 | 12 个布局在 H=4、6、8 的配对加速比分别为 0.886、0.982、1.302。H=6 的区间跨过 1。补测单独控制表内行动优先，H=8 时关闭该功能仍在全部布局提速。 | [分布局结果](results/research/heldout.csv)、[配对统计](results/research/heldout_comparison.csv)、[三组补测](results/research/cache_move_order.csv) |
| 7.3 精确值与上下界 | 关闭表内推荐行动优先，比较五种配置；八宝藏组仅复用上下界时，调用中位数由 2,322 降至 1,357。 | [五组对照](results/research/cache_ablation.csv)、[逐轮记录](results/followup/ablation_raw.csv) |
| 7.4 即时净收益排序 | 穷举 20,736 组面值，再分别改变根节点和内部顺序。反例中四种配置依次调用 41、44、41、47 次。 | [面值组合](results/followup/value_grid.csv)、[分层对照](results/research/ordering_factorial.csv)、[搜索轨迹](results/research/ordering_traces.json) |

`experiments.research build` 读取随附记录，将重建结果写入 `results_reproduced/research/`，不重新计时。[汇总文件](results/research/summary.json)保存原始记录的 SHA-256。补充的历史实验数据一并核验。[重放脚本](report/replay.py)用于核对缓存窗口、收益增量、反例和配对统计。

如需重新计时，以下命令采用第 2.1、4、5 节的实验设置，结果写入 `results_reproduced/`。硬件与系统负载会影响计时。

~~~powershell
python -m experiments.run_path_experiments --studies tie_break --warmups 3 --repeats 21
python -m experiments.run_followup --studies heldout ablation values --methods primary --warmups 2 --repeats 11
python -m experiments.ordering_study
~~~

## 目录与接口

~~~text
main.py                         四题样例与必做对照
src/search/grid_search.py       网格、优先队列和通用 A*
src/search/question1.py         迷宫，附 BFS 对照
src/search/question2.py         加权地形，附同终点查询
src/search/question3.py         博弈树与 Alpha-Beta
src/search/question4.py         关键点距离与宝藏博弈
src/search/variants.py          收益排序、未来增量缓存、置换表与 PVS
experiments/research.py         研究数据核验与采集入口
experiments/ordering_study.py   根/内部排序与独立参考
experiments/run_followup.py     分组采集复测、消融和价值数据
experiments/APPENDIX.md         次要拓展与历史变体的复现
report/                        Markdown、HTML、PDF 和生成脚本
results/                       原始记录与主要实验图表
tests/                         功能与对照核验
~~~

四题函数是 solve_maze、solve_weighted、solve_tree 和 treasure_search。题一返回含起终点的路径，无解返回 []。题二返回最小费用，无解返回 −1。题三接受 TreeNode 或题面 JSON。题四返回 best_target、best_value 与 stats。[附录](experiments/APPENDIX.md)给出调用示例与各题独立运行命令。

## 算法、计数与计时

邻居顺序为上、左、右、下。A* 按 f=g+h 排序，同分默认取较小 h，另有 FIFO。题二进入终点免费，安全下界为 m×max(D−1,0)，m 为非终点最小进入费，D 为曼哈顿距离。有零费用格时下界可能退化为 0。

宝藏每层计一次行动，评价是 A 收益减 B 收益。启用收益排序时，双方均先试自己净收益 Vi−d(p,Ti) 较高的行动。缓存未来分差，区分 EXACT、LOWER、UPPER。root_order 和 internal_order 可分别覆盖根与内部的 input/greedy 顺序，默认沿用变体配置。

A* expanded 只统计实际扫描邻居的格子，终点仅出队。博弈 calls 包含根、叶与命中，pruned_children 只数直接跳过的子分支。计时包括搜索、排序与空表维护，距离矩阵预计算另计。配对加速比与各方法中位耗时的比较分开统计。

报告中的运行时间取自随附的原始实验记录。代码整理后已重新验证搜索结果、节点计数及统计汇总的一致性，实际运行时间可能随运行环境而变化。

表 8 的三组补测使用原 12 个布局。运行 `python -m experiments.cache_move_order` 可重新计时，结果写入 `results_reproduced/cache_move_order/`。[逐轮记录](results/research/cache_move_order_raw.csv)可用于复算表 8。

## 构建报告与打包

编辑 [report/report.md](report/report.md) 后运行以下命令。首次构建需安装报告依赖及 Chromium，随附 PDF 使用 Windows 的宋体、黑体、Times New Roman 和 Cambria Math 排版。

~~~powershell
python -m pip install -r report/requirements.txt
python -m playwright install chromium
python report/build.py
python report/package.py
~~~

构建脚本将正文引用的 [6 张 SVG 插图](report/figures/) 嵌入 HTML，生成带书签的 A4 PDF，检查五页上限、章节书签、图表数量和页面溢出，将检查结果写入 [build_check.json](report/build_check.json)。如需同时更新上一级目录的阅读副本，用 `python report/build.py --export-root ..` 替代普通构建命令；它会同步覆盖上一级的 report.md、report.html 和 report.pdf，并调整 Markdown 图片路径。

打包脚本核对正文、样式、插图、成品与原始记录的哈希，在临时副本中运行单元测试并逐字节比对 11 个重建文件，更新核验记录，最后生成 `../实验二_正式提交版.zip`。压缩包只保留一套报告，包含完整代码和数据。

通常无需重绘插图。如需根据随附数据重绘，在构建前安装 matplotlib 和 numpy，再执行 `python report/plots.py`。其他实验的复现方式见[附录](experiments/APPENDIX.md)。
