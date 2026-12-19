# 模型与检查点

## 从打分到上下文

[Attention.forward](code/models.py) 对 Luong 使用无偏置投影 $k_i=W h_i$，打分 $s_i=q^\top k_i$。在 [CellModel.scale_query](code/extension/controls.py) 中，查询乘以 $1/\sqrt{224}$，等价于缩放全部有效打分。缩放不增加参数。加性分支则计算 $v^\top\tanh(W_q q+W_k h_i)$，可学习非线性组合。

令 $X_j=q_j k_{ij}$。若各乘积不相关且方差均为 $\sigma^2$，则 $\mathrm{Var}(\sum_j X_j)=d\sigma^2$，除以 $\sqrt d$ 后为 $\sigma^2$。真实隐藏维之间可能相关，此时还要加上两两协方差项。原控制组没有记录打分方差。[第四批重训](ADVANCED.md)记录了每个有效查询沿源位置的打分方差和注意力键投影梯度。

对 $p=\mathrm{softmax}(s)$，有 $\partial p_i/\partial s_j=p_i(\delta_{ij}-p_j)$。若某项接近 1，其余项趋于 0，局部雅可比会变小。缩放可使固定打分的分布变平，同时对原始打分求导还会引入 $1/\sqrt d$，因此不能断言梯度必然变大。[梯度曲线](results/depth/luong.png) 记录的是裁剪前全模型梯度范数的批均值，无法直接测量此处的局部导数。

## 手写 Transformer 的实现核对

[显式注意力](code/models.py) · [训练时的 SDPA](code/extension/fit.py) · [同权重映射](code/extension/parity.py) · [数值误差](results/controls/parity.json)

以联合 BPE 的交叉注意力为例，B 为批量，S 为源长度，T 为目标前缀长度。模型维度 256，4 头，每头 64 维。

| 手写操作 | 张量形状 | 官方层中的对应项 |
|---|---|---|
| 目标投影 Q，编码器投影 K、V | Q 为 B×4×T×64，K、V 为 B×4×S×64 | 按 Q、K、V 顺序沿输出维拼接到 in_proj_weight 和 in_proj_bias |
| $QK^\top/8$，屏蔽填充，沿源位置做 softmax | B×4×T×S | 解码器 multihead_attn，源掩码为 memory_key_padding_mask |
| 权重乘 V，转置并合并四头，输出投影 | B×T×256 | out_proj |
| 前馈层与归一化 | 256 → 768 → 256 | linear1、linear2、norm1 至 norm3 |

目标自注意力的键长度为 T，额外屏蔽严格上三角。显式 masked_fill 的 True 表示屏蔽，SDPA 的布尔掩码 True 表示允许。训练使用右填充，因果约束已阻止有效查询访问右侧填充，只有有效目标位置计入损失。左填充不能照搬此简化。

把子层及其 dropout 记作 $F$，归一化记作 $N$。Pre-LN 为 $x+F(N(x))$，雅可比是 $I+J_F J_N$。Post-LN 为 $N(x+F(x))$，雅可比是 $J_N(I+J_F)$。各雅可比在对应输入处计算。前者有直接的恒等路径，后者的残差也经过归一化。两组均保留栈末归一化，单个种子的 BLEU 排序不能推断普遍优劣。

等价检查使用宽度 32、前馈 64 的小网络，关闭 dropout，CPU float64，Pre-LN 和 Post-LN 各三个种子。两条路径共用嵌入、栈末归一化及词表投影。用同一个随机张量对 logits 求内积，忽略填充处的梯度贡献。最大绝对误差为 logits 2.67×10⁻¹⁵、两张嵌入表梯度合计取最大值 1.42×10⁻¹⁴。检查覆盖这些输入和投影方向，未逐项检查全部参数的梯度。训练快速路径另由[搜索测试](code/extension/test_search.py)核对。

## 增量解码的计算和存储

[Decoder.advance 与 reorder](code/extension/search.py) · [配对测速记录](results/extension/speed.json)

固定层数、批量与束宽，生成 T 步，每层宽度 d。若反复处理长度 t 的整个前缀，自注意力打分与加权求和共需 $\sum_{t=1}^T O(t^2d)=O(T^3d)$。缓存历史 K、V 后每次只处理一个查询，变为 $\sum_t O(td)=O(T^2d)$。交叉注意力对应地从 $O(T^2Sd)$ 降到 $O(TSd)$，源 K、V 只投影一次。这里仅计算注意力矩阵相关工作，未包含前馈层、词表投影和束排序。

每层每条束需保存约 $2(T+S)d$ 个 K、V 元素。新增词的位置编码取前缀长度减一，分束后按父索引重排自注意力缓存，允许同一父束被多次选择。交叉注意力缓存在同一句的不同束之间内容相同。当前增量实现使用 Pre-LN 的子层顺序。

CPU 四线程、128 句、束宽 8，两个路径都只对最后位置进行词表投影。各三次耗时中位数为 23.11 秒和 3.96 秒，比值 5.83，六次译文校验值相同。该比值只适用于记录的工作负载。

追加的联合 BPE Transformer 每个种子有 6,315,520 个参数。种子 42、43、44 各自平均验证损失最低的五个检查点，推理时每个种子只加载一份平均权重。集成同时使用这三份权重，共 18,946,560 个参数。各轮损失及分词器指纹见[训练记录](results/extension/training/)，各检查点的 SHA-256 见[集成验证记录](results/extension/validation/joint_avg5_42_43_44/scores.json)。[复现步骤](code/extension/README.md)列出了训练和评分命令。

## 原始词级模型

[运行索引](results/runs/README.md)列出每次训练的配置、最佳轮次、损失曲线和测试状态。训练脚本在验证集负对数似然降低时保存一次 `best.pt`，文件只含模型参数。首个种子上的学习率选择依据是各候选检查点的验证 BLEU-4。

| 模型标识 | 隐藏维度或前馈维度 | 参数量 | 训练次数 | 进入测试 |
|---|---:|---:|---:|---:|
| rnn | 256 | 3,228,988 | 4 | 3 |
| rnn_attention | 208 | 3,202,924 | 3 | 3 |
| transformer | 256 | 3,200,444 | 4 | 3 |
| rnn_narrow | 208 | 3,029,452 | 3 | 3 |
| bigru | 160 | 3,181,052 | 1 | 1 |
| luong | 224 | 3,243,132 | 1 | 1 |

Transformer 的 256 指前馈层维度。`tied` 是代码中供单独试验的权重绑定变体，未计入正式结果。

## 权重校验

仓库不含权重、词表或数据集。[models.sha256](models.sha256) 记录 16 个原始检查点的 SHA-256，文件名相对于原训练输出目录。持有原始检查点时，在包含各运行子目录的位置执行以下命令，将路径替换为本文件所在目录的实际路径。

```bash
sha256sum -c /path/to/Project4/models.sha256
```

校验值用于确认原文件传输完整性。不同硬件和软件环境可能使重新训练的权重产生差异。重新训练时请按[复现步骤](README.md#复现训练)创建独立的输出目录。单次评估需要原训练布局下的 `manifest.json`、对应的配置、词表、验证记录和权重。已有完整测试记录时，脚本直接返回该记录。

```bash
python code/train.py --evaluate work/full/rnn_attention_trial0_seed42 --device cpu
```
