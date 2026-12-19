# CIFAR-10数据准备

从 https://www.cs.toronto.edu/~kriz/cifar.html 下载 **CIFAR-10 python version**，将解压后的 `cifar-10-batches-py` 文件夹放在本目录。

也可用 `--data-dir` 指向已有数据目录。该目录应直接包含 `batches.meta`、`data_batch_1` 至 `data_batch_5` 及 `test_batch`。

数据不随代码上传，仅加载可信的官方pickle文件。
