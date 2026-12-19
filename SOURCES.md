# 导入来源

导入日期：2026-12-19。目录组织参照 Qiuxulan 的课程仓库，实验文件来自以下四个仓库。

| 目录 | 源仓库 | 分支 | 原始提交数 | 文件数 | 导入提交 |
| --- | --- | --- | ---: | ---: | --- |
| Project1 | [NOOBW0808/text-classification-experiment](https://github.com/NOOBW0808/text-classification-experiment) | `main` | 1 | 19 | [`09c968237964a22f325554d2e49a1745927adfc1`](https://github.com/NOOBW0808/text-classification-experiment/commit/09c968237964a22f325554d2e49a1745927adfc1) |
| Project2 | [NOOBW0808/search-algorithms](https://github.com/NOOBW0808/search-algorithms) | `main` | 5 | 134 | [`0f21f9da1cec26b811e8c3cf83b28c677128aae7`](https://github.com/NOOBW0808/search-algorithms/commit/0f21f9da1cec26b811e8c3cf83b28c677128aae7) |
| Project3 | [NOOBW0808/Image-Classification](https://github.com/NOOBW0808/Image-Classification) | `main` | 1 | 40 | [`c12ed39fce7ea8bff6059b9e023842b88da8165d`](https://github.com/NOOBW0808/Image-Classification/commit/c12ed39fce7ea8bff6059b9e023842b88da8165d) |
| Project4 | [NOOBW0808/multi30k-seq2seq](https://github.com/NOOBW0808/multi30k-seq2seq) | `main` | 1 | 841 | [`7916c72a835aa1244f01218490926d4def1eb64a`](https://github.com/NOOBW0808/multi30k-seq2seq/commit/7916c72a835aa1244f01218490926d4def1eb64a) |

采用保留完整历史的合并提交，将每个源仓库的根目录导入到相应的 `ProjectN/` 下。四个项目目录的 Git tree 与各源提交的根 tree 一致，源提交均为合并仓库 `main` 的祖先。

根目录新增总 README、来源索引、通用忽略规则，以及适配目录路径的 GitHub Actions 工作流。项目内部文件保留原样。

可在仓库根目录检查来源，例如：

```bash
git log --graph --oneline --all
git rev-parse HEAD:Project1
git rev-parse 09c968237964a22f325554d2e49a1745927adfc1^{tree}
```

最后两条命令的输出应相同；其他项目可按上表替换目录和提交号。
