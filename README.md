# Contemporary-AI_26Fall

当代人工智能课程实验代码 · DaSE · Fall 2026。

参照 [Qiuxulan 的课程仓库](https://github.com/Qiuxulan/Contemporary-Artificial-Intelligence_26Fall)，按实验编号将四个项目组织到同一仓库。

## 目录

```text
Contemporary-AI_26Fall/
├── Project1/       # 文本分类
├── Project2/       # 搜索算法
├── Project3/       # 图像分类
├── Project4/       # 德语到英语机器翻译
├── .github/workflows/
├── SOURCES.md      # 导入来源与提交记录
└── README.md
```

| 目录 | 实验内容 | 原仓库 |
| --- | --- | --- |
| [Project1](Project1/README.md) | 文本分类：TF-IDF 与传统机器学习 | [text-classification-experiment](https://github.com/NOOBW0808/text-classification-experiment) |
| [Project2](Project2/README.md) | 搜索算法：路径搜索与博弈树 | [search-algorithms](https://github.com/NOOBW0808/search-algorithms) |
| [Project3](Project3/README.md) | 图像分类：CNN 与 CIFAR-10 | [Image-Classification](https://github.com/NOOBW0808/Image-Classification) |
| [Project4](Project4/README.md) | 机器翻译：Multi30k、GRU 与 Transformer | [multi30k-seq2seq](https://github.com/NOOBW0808/multi30k-seq2seq) |

## 使用

```bash
git clone https://github.com/NOOBW0808/Contemporary-AI_26Fall.git
cd Contemporary-AI_26Fall
```

进入对应的 `Project1`、`Project2`、`Project3` 或 `Project4` 目录，再按照该目录中的 README 安装依赖并运行命令。每个项目保留自己的依赖、配置、数据路径及实验记录，建议分别建立 Python 环境。

例如，搜索算法项目仅需 Python 3.10+ 标准库：

```bash
cd Project2
python main.py
python -m unittest discover -s tests -v
```

文本分类的原始 CSV 随仓库保留。图像分类数据和模型权重、机器翻译数据和模型权重的准备方式，见各项目 README。

## 合并与自动检查

四个源仓库的 `main` 分支作为独立 Git 历史导入，各项目目录内容与导入时的源仓库完全一致。原始提交的作者、时间和提交号均予保留，来源快照见 [SOURCES.md](SOURCES.md)。

原有文本分类复现检查和图像分类 CPU 测试已适配到根目录 `.github/workflows/`，分别在对应 `Project` 目录中运行。项目目录内的原始工作流文件保留用于追溯。

由于机器翻译源仓库为私有仓库，合并仓库初始设为私有。四个源仓库继续保留。
