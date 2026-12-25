# 追加实验运行说明

所有命令在 Project4 根目录执行。建议使用 Python 3.11 以上，安装提交包中的 ../requirements.txt。正式训练使用 Python 3.14、PyTorch 2.11.0+cu128、SentencePiece 0.2.3、SacreBLEU 2.5.1。原先 16 次运行对应 code 顶层四份源码。追加实验独立放在 code/extension，沿用原有手写编码器与解码器模块。

## 复核已归档结果

```bash
python experiments/download_dataset.py
python code/extension/test_search.py
python code/extension/audit.py
```

核验需要原始数据，无需权重。脚本按原顺序核对句对校验值，重算词面指标、原评分协议和配对区间，检查按验证集选出的配置。BERTScore 复核保存的逐句 F1 均值。完整推理需重训后执行 semantic。

## 从头复现

```bash
python code/train.py --suite --epochs 20 --trials 2 --seeds 42 43 44 --output work/full
python code/extension/fit.py
python code/extension/diagnose.py
python code/extension/evaluate.py word --device cpu
python code/extension/evaluate.py joint --device cpu
python code/extension/evaluate.py freeze --device cuda
python code/extension/evaluate.py test --device cpu
python code/extension/evaluate.py semantic --device cuda
python code/extension/audit.py --work work --export
python code/extension/figures.py --out work/evaluation
```

有原始训练目录时可跳过第一步，并向 diagnose.py 和 evaluate.py 传入 `--base 原始训练输出目录`。该目录须同时包含 selected_runs.json、对应的配置、词表和 best.pt。fit.py 默认写入 work/joint，参数、源码、数据一致时可从 last.pt 恢复。每个种子保留验证 NLL 最低的五个轮次及最近一次训练状态，训练目录仅用于本实验。修改设置请同时更换 --work 和 --out。评测输出写入 work/evaluation。CPU 环境可显式传入 --device cpu。训练、评分及图表文件均不依赖其他学生的仓库。

- 训练只用原始训练集拟合小写联合 BPE，词表 6,144，开启字节回退。源、目标、输出共享嵌入参数。模型宽度 256、4 头、前馈宽度 768，编码和解码各 3 层 Pre-LN。训练用 PyTorch SDPA 计算注意力，支持回到原有显式实现提取权重。批量 160，AdamW、800 步预热、峰值 0.0015、平方根倒数衰减、标签平滑 0.1、裁剪阈值 1。训练用 BF16 自动混合精度，生成用 FP32。
- 每个种子取验证 NLL 最低的一轮或最低五轮参数算术平均。每种设置比较贪心、宽度 8 的束搜索和候选重排。搜索期间以累计 log 概率除以 ((5+L)/6) 排序，L 含结束符，结束后分数和长度保持不变。lp0.6、lp1.4 仅在相同最终候选上调整长度惩罚指数。mbr 在八个候选上按原始对数概率、温度 1.5 加权，最大化期望 1 至 3 元组 F1 的均值，未使用参考译文。最大生成长度 64。
- 按完整验证集的三种子平均 BLEU-4 共同选择单模型设置。三模型集成沿用单模型选定的权重策略，逐步平均词概率，再独立验证解码策略。集成需要三份模型，单列成本。freeze 写入 selection.json，test 核对权重和选择记录后生成译文，semantic 独立计算语义分数。
- 追加训练、集成验证和语义评分使用 RTX 5060 Laptop GPU（8 GB）。单模型验证和最终十组测试译文使用 CPU 五线程。不同硬件上的验证用时不可直接比较。显存有限时可将上方两处 cuda 换成 cpu。单模型与集成都选中 avg5 和 lp1.4，词级 Transformer 选中 lp0.6，加性注意力 GRU 选中 mbr。
- BLEU-1/2/4 使用小写 13a 和指数平滑。ROUGE-L 按相同分词取逐句 F1 均值乘 100。BERTScore 使用 microsoft/deberta-large-mnli 默认配置与原始英文参考，保存逐句 F1。test.json 的 original_protocol 同时保留原先 NLTK 和正则分词结果。paired.json 在固定训练结果上用相同样本索引重采样 2,000 次，逐种子重算语料 BLEU-4 再求平均，区间反映测试句抽样波动。
- diagnose.py 在真实目标前缀下排除 PAD、UNK、BOS、EOS 目标位置。保留解码器初始状态，分别使用正常、均匀及全零上下文，统计词级 NLL 变化和最高注意力落在源句边界的比例。熵按有效源长的自然对数归一化。另取验证集前 128 句，在 CPU 四线程上交替跑三次完整前缀和缓存解码，均只投影末位置，比较译文与中位用时。

## 方法出处

1. Sennrich, Haddow & Birch (2016). Neural Machine Translation of Rare Words with Subword Units. ACL.
2. Kudo & Richardson (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. EMNLP System Demonstrations.
3. Vaswani et al. (2017). Attention Is All You Need. NeurIPS. 位置编码、参数共享、学习率调度和检查点平均。
4. Wu et al. (2016). Google's Neural Machine Translation System. arXiv:1609.08144. 长度惩罚。
5. Kumar & Byrne (2004). Minimum Bayes-Risk Decoding for Statistical Machine Translation. HLT-NAACL. 此处采用自定义候选集和效用函数。
6. Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
7. Post (2018). A Call for Clarity in Reporting BLEU Scores. WMT.
8. Zhang et al. (2020). BERTScore: Evaluating Text Generation with BERT. ICLR.
9. Luong, Pham & Manning (2015). Effective Approaches to Attention-based Neural Machine Translation. EMNLP.
