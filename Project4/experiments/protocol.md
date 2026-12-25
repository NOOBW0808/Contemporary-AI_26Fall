# Multi30k 德译英实验方案

以下说明训练脚本生成的原始文件。归档时将汇总表和分析结果放在 results 下，各次运行另存于 results/runs 下，配置见 [configs](configs/)。

## 实验安排

| 组别 | 实现 | 使用种子 | 用途 |
|---|---|---|---|
| rnn | 单向 GRU，隐藏维度 256 | 42、43、44 | 公共参数预算 |
| rnn_attention | 加性注意力 GRU，按预算选择宽度 | 42、43、44 | 注意力主实验 |
| transformer | 手写 Pre-LN，4 头，编码和解码各两层 | 42、43、44 | 等预算架构对照 |
| rnn_narrow | 无注意力 GRU，自动沿用注意力 GRU 宽度 | 42、43、44 | 同宽对照，允许总参数不同 |
| bigru | 双向编码、桥接及加性注意力 | 42 | 探索双向上下文 |
| luong | 全局乘性注意力 | 42 | 探索打分机制 |

默认共 16 次训练。先在首个种子分别为基础 GRU、Transformer 比较学习率 0.001 和 0.0005，固定 dropout 0.2。各 GRU 组共用基础 GRU 选出的学习率，便于对照，此安排未分别寻找各变体的最佳学习率。两组胜出配置复用首个种子的训练结果。训练采用 AdamW，权重衰减 0.01，标签平滑 0.1，梯度裁剪 1，batch 64，按验证 NLL 使用 ReduceLROnPlateau（patience=2，factor=0.5），早停耐心为 5。计时区分纯训练时间和含验证、存盘的拟合时间。

仅从训练集建词表，小写正则分词，最低词频 2。原始划分为 29000/1014/1000，数据与代码指纹写入 manifest.json。解码输入和标签错开一个位置，损失忽略 PAD。GRU 使用打包序列。加性注意力按当前解码状态计算上下文再融合输出。Transformer 显式实现正弦位置编码、缩放点积多头注意力、掩码、残差、前馈层及层归一化。词向量 128 维，在公共预算附近匹配循环宽度或前馈层宽度。

每次保留最低验证 NLL 的检查点，按对应验证 BLEU-4 选超参数。全部选择完成后统一贪心解码测试，默认上限 60，遇 EOS 结束。保留原始英文参考。BLEU-1/2/4 用 NLTK 语料级 method3，ROUGE-L 取逐句 LCS F1 均值，两者均按统一小写正则分词、0–100 计。BERTScore 使用指定模型及库默认参数，取平均 F1，范围按原值报告。comparison.csv 和 summary.json 保存均值与样本标准差，单种子标准差留空。运行目录中包含配置、词表、权重、逐轮时间及损失、验证和测试逐句预测。

## 三项补充实验

1. **两组注意力对照**。在 study/attention_gain.csv 读取 all 行。逐种子分别计算「注意力 GRU − 普通 GRU」和「注意力 GRU − 同宽 GRU」。前一组比较近似相同的总参数预算，后一组固定循环宽度，但增加了注意力参数。对照结果若不一致，分别说明两种约束，勿把差异全归因于注意力。
2. **长句收益**。study/length.csv 和 length.png 按原始德语空白分词划分 1–10、11–15、16 词及以上三组。所有模型共享分组，逐组重算语料 BLEU-4 和 ROUGE-L。结合各组样本数和配对增益，查看长句相对短句的收益在三个种子上是否同向。分组也会改变词汇难度，无法单独证明句长的因果影响。
3. **注意力与遮挡**。首个训练种子上，使用固定随机种子 2026 从验证集预选 128 句，每句抽一个英文参考词，要求源端至少两个候选词。两端排除特殊符号、未知词和无字母的词元。给定相同真实前缀，取 GRU 加性注意力或 Transformer 末层跨头平均交叉注意力。把每个候选源词分别替换成 UNK，重新编码，计算原始目标词对数概率减去替换后对数概率。每句比较最高注意力位置与其余位置的平均下降量。正值表示遮挡该位置造成更大下降，负值和反例也保留。替换会改变整句编码，结果只反映输入敏感性。study/occlusion_summary.json 汇总差值和正值占比，occlusion_cases.json 保存逐词数据，occlusion.png 固定展示第一条抽样，防止事后挑例。试跑只抽 4 句。

## 参考文献

- Cho et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. EMNLP.
- Schuster & Paliwal (1997). Bidirectional Recurrent Neural Networks. IEEE Transactions on Signal Processing.
- Bahdanau et al. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR.
- Luong et al. (2015). Effective Approaches to Attention-based Neural Machine Translation. EMNLP.
- Press & Wolf (2017). Using the Output Embedding to Improve Language Models. EACL.
- Vaswani et al. (2017). Attention Is All You Need. NeurIPS.
