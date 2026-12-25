# 作业四 · Multi30k 德语到英语机器翻译

[实验报告](report.pdf) · [完整运行说明](code/README.md) · [单头消融原始结果](code/results/advanced/heads.csv)

## 环境与数据

解压后在有 requirements.txt 的目录打开终端。建议使用 Python 3.11 以上的独立环境，先按设备安装 PyTorch，再执行：

```bash
python -m pip install -r requirements.txt
cd code
python main.py prepare
```

后续命令都在 **main.py 所在的目录** 执行。prepare 首次运行时联网下载 [指定版本](code/experiments/plan.json) 的 Multi30k，并检查训练、验证和测试集分别为 29,000、1,014、1,000 对。若已有 datasets.save_to_disk 保存的数据，给 prepare 和后续读取数据的命令都加上 `--data 数据目录`。提交包不含数据集和模型。

## 单头消融

**复核报告中的 108 次干预**（无需训练或 GPU）：

```bash
python code/extension/audit_advanced.py --part heads
```

脚本从归档译文和验证集参考译文重新计算 BLEU-4 和译文改变的句数，核对原权重指纹记录、NLL 记录及撤销干预后的恢复记录。成功时显示 `108 head interventions checked`。这一操作不重新计算模型的前向输出。

**独立重训并重新计算 BLEU-4、NLL 和逐句预测**：

```bash
python reproduce_heads.py
```

程序自动选择 CUDA 或 CPU，建议用 GPU。种子为 42、43、44，各训练 40 轮联合 BPE Transformer，分别平均验证集 NLL 最低的五轮权重。每个种子在完整验证集上跑基线，再依次屏蔽编码器自注意力、解码器自注意力和交叉注意力中的单个头（3 类 × 3 层 × 4 头）。撤销干预后检查译文、BLEU-4 和 NLL 是否与基线一致。

结果写入 `work/reproduce_heads/heads.csv`，逐句预测保存在其同级的 `heads/` 中。drop 为基线 BLEU-4 减去屏蔽后的 BLEU-4，delta_nll 为屏蔽后的 NLL 减去基线 NLL，changed 为发生变化的句数。对照[报告对应的汇总](code/ADVANCED.md)时，建议比较三类注意力的平均变化。不同训练环境下，数值和影响最大的头编号可能变化。

只检查流程可用 `python reproduce_heads.py --seeds 42 --epochs 5 --work work/quick_heads`，该短跑不代表报告成绩。完成前三批训练后也可用 `python reproduce_heads.py --joint work/unified/joint --work work/heads_from_unified` 复用已训练的三组检查点。更换配置请另选工作目录。原 advanced.py 的 heads 和 all 命令仅用于持有原始权重的场景。

## 其他实验

依次核验前三批、第四批及第五批已有结果：

```bash
python main.py verify
python advanced.py verify
python code/extension/factor_score.py verify
```

核验使用归档的 BERTScore 分数。重新计算语义分数需要下载评分模型。完整训练和评测命令见[前三批](code/README.md)、[第四批](code/ADVANCED.md)和[第五批](code/FACTORS.md)。这些文档中所说的项目根目录或 Project4 均指解压后含 main.py 的 code 目录。
