# 作业四 · Multi30k 德语到英语机器翻译

本仓库提供 GRU 和 Transformer 的训练与推理代码、实验配置、逐句译文和核验脚本。核验已有结果只需准备 Multi30k 数据集，无需下载模型权重或重新训练。

**[实验分析汇总与统一成绩](ANALYSIS.md)** · [训练预算](results/analysis/budget.csv) · [学习率选择](results/analysis/learning_rate.csv) · [逐次成绩](results/controls/systems.csv)

**[第四批实验与结论](ADVANCED.md)** · [三种子五指标](results/advanced/averages.csv) · [单头消融复现](#单头消融复现) · [逐头热图](results/advanced/heads.png) · [Luong 训练动态](results/advanced/luong.png)

**[第五批实验与复现方法](FACTORS.md)** · [输入馈送与 Transformer 层数、前馈宽度对照](results/factors/averages.csv) · [配对区间](results/factors/paired.json)

前三批共 38 次训练、820 轮、43 份测试输出，使用[原均值表](results/controls/averages.csv)。第四批追加 23 次训练、520 轮、23 份测试输出。第五批在同一设备上重训 18 次、480 轮，增加 18 份测试输出。合计 79 次训练、1,820 轮、84 份测试输出。一次训练可对应多种解码方式。汇总采用小写 SacreBLEU 13a，历史 [NLTK 汇总](results/comparison.csv) 和[早期分析](results/results.md)保留原口径。

## 统一入口

以下命令都在 `Project4/`（main.py 所在目录）运行。建议 Python 3.11 以上，按设备安装 PyTorch，再执行 `python -m pip install -r requirements.txt`。数据默认放在 data/multi30k。已在上级目录准备好数据时，在需要数据的命令末尾加 `--data ../data/multi30k`。main.py 和 advanced.py 支持用 `--dry-run` 预览命令。

### 核验仓库中的实验结果

```bash
python main.py prepare
python main.py audit
python main.py verify
python advanced.py verify
python code/extension/factor_score.py verify
```

prepare 检查划分，数据缺失时才下载。main.py 的 audit 和 verify 对应前三批实验，后者包含模型、缓存、同权重映射、分析表和目标词元计数。advanced.py 的 verify 对应第四批实验，包含三种子合并、逐句译文复算、注意力诊断和配对区间核对。factor_score.py 的 verify 复核第五批的训练记录、逐句译文及配对比较。三套核验都读取已保存的 BERTScore 记录，无需训练权重。只装了 Python 时，`python experiments/depth.py` 和 `python experiments/budget.py` 可以离线核对前三批的分析表。

保留旧命令 `python main.py evaluate`，未指定分组或工作目录时等同于 audit。单独运行 `python main.py analyze` 会重新导出仓库中的分析表、诊断图和 ANALYSIS.md 成绩区块。要分析自己训练的结果，请显式指定工作目录。

### 复现训练

以下命令会启动前三批训练和模型评测。三批训练和后续命令使用同一个目录。可给 train 和 evaluate 加 `--device cpu` 或 `--device cuda`。

```bash
python main.py train --work work/unified
python main.py evaluate --group all --work work/unified
python main.py analyze --work work/unified
python main.py verify --work work/unified
```

| 命令或分组 | 输入和输出（相对工作目录） |
|---|---|
| train / evaluate --group baseline | full/ 中的基础组。训练结束时已做选模、测试和遮挡分析，单独评估时核对这些记录 |
| train / evaluate --group extension | joint/ 中的联合 BPE 权重。评估还需要 full/，输出到 evaluation/ |
| train / evaluate --group controls | controls/ 中的控制组权重。单独评估的 19 份成绩索引在 control_results/standalone/ |
| evaluate --group all | 按顺序核对基础组、评测扩展与控制组，写入 control_results/systems.csv 和 averages.csv，覆盖 43 份输出 |
| audit --work | 只读复算当前目录的三组结果。无需模型权重 |
| analyze --work | 根据完整评估结果生成 depth/ 下的十张表、四幅图，以及 analysis/ 下的四张表和 scores.md |
| verify --work | 完整评估和分析完成后，逐项核对该目录中的记录 |

用 `--work` 选择自己的结果时，跨组分析只读取该目录。缺文件时会报错。分批评估后再执行一次 `evaluate --group all` 即可汇总。未指定目录的训练和显式分组评估默认使用 work/unified。工作目录中的 sources.json 记录代码和数据指纹，progress.json 记录执行状态与失败原因。请在同一目录依次运行各命令。重复执行会复用已完成的生成和语义评测步骤，重新核对结果并汇总。如果手动修改了输出，需要一并移除对应的 done 标记。

基础组用 last.pt 保存模型、优化器、调度器、早停计数、随机状态和数据加载顺序。联合组用 last.pt，控制组用 state.pt。中断后重复原命令可从上一个完整轮次恢复。修改训练代码或数据后请另选工作目录。

第四批补跑与统计沿用前三批的固定归档，详见[核验与复现](ADVANCED.md#核验与复现)。

### 单头消融复现

**独立重训**无需原始检查点。在 `Project4/` 下执行：

```bash
python main.py prepare
python reproduce_heads.py
```

[复现脚本](reproduce_heads.py) 自动选择 CUDA 或 CPU。种子 42、43、44 各训练 40 轮联合 BPE Transformer，分别取验证集 NLL 最低的五轮做权重平均。每个种子在完整验证集上依次屏蔽 36 个头，共 108 次干预。撤销屏蔽后检查译文、BLEU-4 和 NLL 是否恢复至基线。

汇总表写入 `work/reproduce_heads/heads.csv`，逐句预测保存在 `work/reproduce_heads/heads/`。其中 `drop` 为 BLEU-4 降幅，`delta_nll` 为 NLL 增量，`changed` 为译文改变的句数。不同环境重训得到的数值和头编号可能变化，建议对照[原实验](ADVANCED.md)比较三类注意力的平均变化。

- 只测试流程：`python reproduce_heads.py --seeds 42 --epochs 5 --work work/quick_heads`。这次短跑不代表报告成绩。

**复核报告中的 108 次干预**只需准备数据，然后运行 `python code/extension/audit_advanced.py --part heads`。脚本从归档译文复算 BLEU-4 和改变的句数，核对保存的 NLL 和恢复记录，不重新运行模型。成功时显示 `108 head interventions checked`，可查看[原始结果表](results/advanced/heads.csv)。

### 重新生成辅助图

以下两个脚本读取已有记录，生成控制组训练曲线、错误统计图、联合组训练曲线和解码策略图，同时更新各组的注意力诊断图。运行时无需训练或加载模型权重。

```bash
python code/extension/plot_controls.py
python code/extension/figures.py
```

### 翻译单句

单句翻译需要本地训练权重，仓库不含权重。词级模型使用选中的 best.pt 和贪心解码。joint 和 ensemble 还需要扩展组已完成验证选模，按 selection.json 加载相应权重和解码策略。

```bash
python main.py translate --work work/unified --model transformer --seed 42 --text "Ein Kind spielt im Park."
python main.py translate --work work/unified --model joint --text "Ein Kind spielt im Park."
python main.py translate --work work/unified --model ensemble --text "Ein Kind spielt im Park."
python main.py translate --work work/repeat --model feeding --seed 42 --text "Ein Kind spielt im Park."
```

词级可选 rnn、rnn_narrow、rnn_attention、transformer、bigru 和 luong。默认使用 CPU、种子 42。bigru 和 luong 只有种子 42，集成固定加载所选的三个种子。

### 评分与环境

统一表按小写 SacreBLEU 2.5.1、13a、指数平滑和逐句 ROUGE-L F1 均值统计。原始 NLTK 口径保留在历史表及逐次成绩的附加列。BERTScore 使用原始英文参考和 microsoft/deberta-large-mnli 的默认设置。复核时读取已保存的分数，重新生成语义分数需要运行评测。

本地复核使用 Python 3.14.7、PyTorch 2.11.0+cu128、datasets 5.0.1、numpy 2.5.5、nltk 3.10.4、matplotlib 3.11.2、sentencepiece 0.2.3、sacrebleu 2.5.1、bert-score 0.3.13 和 transformers 4.57.6。历史训练环境分别见[基础组](results/environment.json)、[联合组](results/extension/training/joint_42.json)和[控制组](results/controls/runtime.json)。不同设备上的重新训练结果可能有差异。

## 证据索引

| 问题 | 文件 |
|---|---|
| 训练预算与收敛 | [累计更新](results/analysis/steps.csv) · [跨种子波动](results/analysis/variation.csv) · [末段变化](results/depth/tail.png) |
| 注意力峰值与遮挡 | [图](results/depth/masking.png) · [逐词记录](results/depth/masks.csv) |
| Luong 缩放 | [分种子曲线](results/depth/luong.png) · [边界与熵](results/depth/luong.csv) |
| 消融与解码 | [配对区间](results/depth/effects.png) · [验证候选](results/extension/validation.csv) · [参数与性能](results/depth/efficiency.csv) |
| 错误分析 | [译例](results/depth/translations.csv) · [句长](results/controls/length.csv) · [词面统计](results/controls/errors.csv) |

[模型与公式](MODELS.md) · [词级实验](experiments/protocol.md) · [联合 BPE](code/extension/README.md) · [控制组](code/extension/CONTROLS.md) · [分析字段说明](results/depth/README.md)
