# 运行索引

每次训练的配置与输出使用同一运行名。表中验证分数对应最低验证 NLL 的检查点。仅参与学习率选择的两次训练没有测试分数。

[全量训练记录](../results.md) · [按种子查看指标](../test_runs.csv) · [逐轮数据](../epochs.csv)

| 运行与配置 | 学习率 | 最佳轮次 | 验证 BLEU-4 | 测试 BLEU-4 | 图表 |
|---|---:|---:|---:|---:|---|
| [rnn_trial0_seed42](rnn_trial0_seed42/) · [配置](../../experiments/configs/rnn_trial0_seed42.json) | 0.001 | 19 | [16.95](rnn_trial0_seed42/validation.json) | [17.39](rnn_trial0_seed42/test.json) | [损失](rnn_trial0_seed42/loss.png) |
| [rnn_trial1_seed42](rnn_trial1_seed42/) · [配置](../../experiments/configs/rnn_trial1_seed42.json) | 0.0005 | 20 | [15.72](rnn_trial1_seed42/validation.json) | 仅验证 | [损失](rnn_trial1_seed42/loss.png) |
| [rnn_selected_seed43](rnn_selected_seed43/) · [配置](../../experiments/configs/rnn_selected_seed43.json) | 0.001 | 20 | [18.89](rnn_selected_seed43/validation.json) | [19.50](rnn_selected_seed43/test.json) | [损失](rnn_selected_seed43/loss.png) |
| [rnn_selected_seed44](rnn_selected_seed44/) · [配置](../../experiments/configs/rnn_selected_seed44.json) | 0.001 | 20 | [18.26](rnn_selected_seed44/validation.json) | [18.47](rnn_selected_seed44/test.json) | [损失](rnn_selected_seed44/loss.png) |
| [rnn_attention_trial0_seed42](rnn_attention_trial0_seed42/) · [配置](../../experiments/configs/rnn_attention_trial0_seed42.json) | 0.001 | 20 | [34.45](rnn_attention_trial0_seed42/validation.json) | [34.96](rnn_attention_trial0_seed42/test.json) | [损失](rnn_attention_trial0_seed42/loss.png) · [注意力](rnn_attention_trial0_seed42/attention.png) |
| [rnn_attention_selected_seed43](rnn_attention_selected_seed43/) · [配置](../../experiments/configs/rnn_attention_selected_seed43.json) | 0.001 | 20 | [33.16](rnn_attention_selected_seed43/validation.json) | [34.40](rnn_attention_selected_seed43/test.json) | [损失](rnn_attention_selected_seed43/loss.png) · [注意力](rnn_attention_selected_seed43/attention.png) |
| [rnn_attention_selected_seed44](rnn_attention_selected_seed44/) · [配置](../../experiments/configs/rnn_attention_selected_seed44.json) | 0.001 | 20 | [34.47](rnn_attention_selected_seed44/validation.json) | [35.12](rnn_attention_selected_seed44/test.json) | [损失](rnn_attention_selected_seed44/loss.png) · [注意力](rnn_attention_selected_seed44/attention.png) |
| [transformer_trial0_seed42](transformer_trial0_seed42/) · [配置](../../experiments/configs/transformer_trial0_seed42.json) | 0.0005 | 19 | [36.80](transformer_trial0_seed42/validation.json) | 仅验证 | [损失](transformer_trial0_seed42/loss.png) |
| [transformer_trial1_seed42](transformer_trial1_seed42/) · [配置](../../experiments/configs/transformer_trial1_seed42.json) | 0.001 | 17 | [37.70](transformer_trial1_seed42/validation.json) | [37.84](transformer_trial1_seed42/test.json) | [损失](transformer_trial1_seed42/loss.png) |
| [transformer_selected_seed43](transformer_selected_seed43/) · [配置](../../experiments/configs/transformer_selected_seed43.json) | 0.001 | 17 | [37.58](transformer_selected_seed43/validation.json) | [37.69](transformer_selected_seed43/test.json) | [损失](transformer_selected_seed43/loss.png) |
| [transformer_selected_seed44](transformer_selected_seed44/) · [配置](../../experiments/configs/transformer_selected_seed44.json) | 0.001 | 18 | [37.06](transformer_selected_seed44/validation.json) | [38.15](transformer_selected_seed44/test.json) | [损失](transformer_selected_seed44/loss.png) |
| [rnn_narrow_trial0_seed42](rnn_narrow_trial0_seed42/) · [配置](../../experiments/configs/rnn_narrow_trial0_seed42.json) | 0.001 | 20 | [18.76](rnn_narrow_trial0_seed42/validation.json) | [18.66](rnn_narrow_trial0_seed42/test.json) | [损失](rnn_narrow_trial0_seed42/loss.png) |
| [rnn_narrow_selected_seed43](rnn_narrow_selected_seed43/) · [配置](../../experiments/configs/rnn_narrow_selected_seed43.json) | 0.001 | 20 | [17.69](rnn_narrow_selected_seed43/validation.json) | [18.76](rnn_narrow_selected_seed43/test.json) | [损失](rnn_narrow_selected_seed43/loss.png) |
| [rnn_narrow_selected_seed44](rnn_narrow_selected_seed44/) · [配置](../../experiments/configs/rnn_narrow_selected_seed44.json) | 0.001 | 20 | [18.20](rnn_narrow_selected_seed44/validation.json) | [18.10](rnn_narrow_selected_seed44/test.json) | [损失](rnn_narrow_selected_seed44/loss.png) |
| [bigru_trial0_seed42](bigru_trial0_seed42/) · [配置](../../experiments/configs/bigru_trial0_seed42.json) | 0.001 | 20 | [36.25](bigru_trial0_seed42/validation.json) | [35.98](bigru_trial0_seed42/test.json) | [损失](bigru_trial0_seed42/loss.png) · [注意力](bigru_trial0_seed42/attention.png) |
| [luong_trial0_seed42](luong_trial0_seed42/) · [配置](../../experiments/configs/luong_trial0_seed42.json) | 0.001 | 20 | [18.33](luong_trial0_seed42/validation.json) | [18.40](luong_trial0_seed42/test.json) | [损失](luong_trial0_seed42/loss.png) · [注意力](luong_trial0_seed42/attention.png) |
