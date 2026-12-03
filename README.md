# Image Classification

CIFAR-10 图像分类 · model_1.2

基于PyTorch的模块化CNN分类实验。直接用Python `pickle` 解析CIFAR-10官方Python版，完成数据划分、训练、验证选轮、全量重训、独立测试及Grad-CAM / LayerCAM可视化。

当前八层CNN在一次固定种子实验中的测试准确率为 **85.04%（8504/10000）**，最高验证准确率为 **85.32%**，选中第 **17** 轮。详细记录及限制见 [EXPERIMENTS.md](EXPERIMENTS.md)。仓库提供代码及轻量实验记录；数据、权重和完整生成图集需自行准备或运行生成。

## 模型与默认配置

```text
输入 RGB [3,32,32]
→ Conv(3→32)    → ReLU → Conv(32→32)   → ReLU → MaxPool [32,16,16]
→ Conv(32→64)   → ReLU → Conv(64→64)   → ReLU → MaxPool [64,8,8]
→ Conv(64→128)  → ReLU → Conv(128→128) → ReLU → MaxPool [128,4,4]
→ Conv(128→256) → ReLU → Conv(256→256) → ReLU → MaxPool [256,2,2]
→ Flatten → Linear(1024→128) → ReLU → Dropout(0.5) → Linear(128→10)
```

卷积核3×3、步长1、填充1；最大池化窗口和步长为2。输出为logits，使用交叉熵损失。参数量 **1,304,746**。

| 配置 | 默认值 |
| --- | --- |
| 数据划分 | 45000训练 / 5000验证，最终50000重训 / 10000测试 |
| 优化器 | Adam，初始学习率0.001，weight_decay=0.0001 |
| 正则化 | 隐藏全连接ReLU之后Dropout，p=0.5 |
| 初始化 | 卷积及隐藏全连接Kaiming normal，输出层Xavier uniform，偏置为0 |
| 数据增强 | 填充4像素、随机裁剪32×32、50%水平翻转、颜色扰动 |
| 颜色扰动 | 亮度/对比度/饱和度系数分别从[0.8,1.2]采样，顺序随机 |
| 学习率调度 | CosineAnnealingLR，T_max=20，eta_min=0.00001 |
| 验证预算 | 完整20轮，按验证准确率选轮 |
| 批大小 / 随机种子 | 128 / 42 |

## 安装

建议 **Python 3.11**。命令在仓库根目录执行，无需其他模型版本的文件。

Windows PowerShell（CPU）：

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

支持CUDA 12.8的NVIDIA环境，可将PyTorch安装索引替换为 `https://download.pytorch.org/whl/cu128`。其他硬件请按 [PyTorch安装说明](https://pytorch.org/get-started/locally/) 选择兼容包。

Linux / macOS：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

可解释性绘图额外安装：

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements_gradcam.txt
```

后续Linux / macOS命令可将PowerShell解释器调用替换为激活环境后的 `python`。

## 数据准备

从 [CIFAR-10官网](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 **CIFAR-10 python version**，解压为：

```text
data/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

也可通过 `--data-dir` 指向已有目录，该目录应直接包含上述文件。程序不自动下载，也不使用torchvision数据集接口。仅使用可信的官方pickle文件。

## 训练与评估

完整默认流程：

```powershell
& .\.venv\Scripts\python.exe -X utf8 train.py

# 数据放在其他位置时，例如：
& .\.venv\Scripts\python.exe -X utf8 train.py --data-dir 'D:\datasets\cifar-10-batches-py'
```

调参及策略对比只使用验证集：

```powershell
& .\.venv\Scripts\python.exe -X utf8 train.py --scheduler none --validation-only
& .\.venv\Scripts\python.exe -X utf8 train.py --scheduler cosine --validation-only
```

流程：固定分层划分 → 完整训练与验证20轮 → 按验证准确率最高者选轮（并列比较验证损失，再并列取较早轮次）→ 重新初始化模型、优化器及调度器，用全部50000张重训所选轮数 → 保存最终权重 → 首次读取10000张测试图像。测试结果不参与选轮或调参。

训练增强仅作用于训练视图；验证和测试仅归一化到[-1,1]，使用eval模式，关闭梯度和Dropout。日志loss为交叉熵，L2通过Adam的weight_decay作用于更新。训练日志受增强、Dropout和轮内参数更新影响，不能直接把训练/验证曲线间距作为同模式泛化差距；另有干净训练/验证诊断文件。

每次在 `results/results_时间戳/` 创建独立目录，保存配置、环境、划分索引、结构、学习率、逐轮指标、选轮结果及诊断。完整模式另含 `final_model.pt`、`test_metrics.json`、`per_class_accuracy.csv`、`confusion_matrix.csv`、`test_report.txt`。混淆矩阵行=真实类别，列=预测类别；每类准确率对应该类召回率。

独立评估（将 `<run>` 替换为实际目录名）：

```powershell
& .\.venv\Scripts\python.exe -X utf8 evaluate.py --checkpoint 'results/<run>/final_model.pt'
```

数据不在默认位置时追加 `--data-dir`。默认输出到权重目录的 `evaluation/`，已存在时通过 `--output-dir` 指定新目录。选轮阶段的 `selected_model.pt` 不作为最终测试权重。

## 学习率与参数

每轮结束后更新调度器。第1轮使用0.001，第11轮0.000505，第20轮约0.000016094；完成20轮后才达到0.00001。若选中17轮，全量重训保留T_max=20，仅执行前17轮。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--data-dir` | 仓库内data/cifar-10-batches-py | 官方Python批次目录 |
| `--output-dir` | 仓库内results | 自动创建运行子目录 |
| `--epochs` | 20 | 验证轮数及余弦周期 |
| `--batch-size` / `--seed` | 128 / 42 | 批大小、种子 |
| `--learning-rate` / `--min-lr` | 0.001 / 0.00001 | 初始、最低学习率 |
| `--scheduler` | cosine | cosine / none |
| `--augmentation` | both | none / crop_flip / color_jitter / both |
| `--dropout` / `--weight-decay` | 0.5 / 0.0001 | Dropout与L2 |
| `--conv-layers` | 8 | 8层默认结构或2层对照 |
| `--initialization` | auto | auto / default / kaiming |
| `--val-per-class` | 500 | 每类验证数 |
| `--num-workers` / `--device` | 0 / auto | 加载进程数及auto / cpu / cuda |
| `--validation-only` | 关闭 | 仅训练和验证，不读取测试集 |

`auto`初始化在8层使用Kaiming/Xavier，2层使用PyTorch默认初始化。完整参数见 `train.py --help`。

## Grad-CAM与LayerCAM

先安装可视化依赖。固定全量重训模型、使用eval模式解释预测类别；误分类样本另解释真实类别。完整图集包含10000张测试图，会生成大量文件。

```powershell
& .\.venv\Scripts\python.exe -X utf8 build_gradcam_atlas.py --checkpoint 'results/<run>/final_model.pt'
& .\.venv\Scripts\python.exe -X utf8 add_layercam_atlas.py
& .\.venv\Scripts\python.exe -X utf8 make_cam_preview.py
```

为数据不在默认位置的相关命令追加 `--data-dir`。先生成Grad-CAM，再追加LayerCAM，最后生成六类动物示例。浏览 `gradcam_atlas/index.html`。Grad-CAM生成还需同一训练目录中的 `test_metrics.json` 核对预测。图集迁移后，可用 `add_layercam_atlas.py --checkpoint` 覆盖原权重路径，并校验权重散列一致。

默认层针对8层CNN，使用 `features.17`（4×4）和 `features.12`（8×8）。2层对照不适用于这些图集脚本。中文字体自动尝试微软雅黑、Noto Sans CJK和苹方；也可设置字体文件路径：

```powershell
$env:CIFAR10_FONT = 'C:\Windows\Fonts\msyh.ttc'
```

热力图每张/每层独立归一化后上采样，不能当作像素级分割、跨图绝对响应或因果证明。

## 结构与检查

| 文件 | 职责 |
| --- | --- |
| config.py / train.py | 配置、两阶段训练 |
| data.py / augmentation.py | pickle解析、划分、增强 |
| model.py / optimization.py | CNN、初始化、优化器、调度器 |
| engine.py / metrics.py / utils.py | 训练评估循环、指标、复现记录 |
| evaluate.py | 最终权重恢复与测试 |
| gradcam.py | Grad-CAM / LayerCAM计算 |
| build_gradcam_atlas.py / add_layercam_atlas.py / make_cam_preview.py | 图集与示例 |
| tests/ | 模型、数据隔离、调度、权重兼容及CAM检查 |
| docs/reference_run/ | 已完成实验的轻量日志和指标 |

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

检查使用合成数据，无需CIFAR-10。GitHub Actions自动运行CPU检查。固定种子和确定性算法帮助同环境复现，不保证不同硬件/依赖逐位一致；85.04%为单次实验记录。

## 提交GitHub

见 [GITHUB_UPLOAD.md](GITHUB_UPLOAD.md)。`.gitignore`排除数据、虚拟环境、权重、运行输出和生成图集，原有本地文件保留。
