# OneRec V2 从模拟曝光学习

[完整实验](guide.md) · [算法原理](theory.md) · [奖励机制](reward/README.md) · [模块首页](../README.md)

解码器各层共享用户历史键值。监督训练后，模型按当前策略采样一屏视频。模拟用户逐条给出观看反馈，GBPO 用这些反馈调整模型。整个实验可以在 CPU 上独立运行。

## 代码组织

```text
onerec/v2/
├── model.py         # 组装共享历史键值的解码层
├── train.py         # 配置并启动监督训练
├── reward/          # 奖励实验入口
└── alignment/       # 策略对齐流程
    ├── rollout.py   # 串联采样、模拟反馈与优势计算
    └── train.py     # 启动 GBPO 对齐
```

[监督训练](train.py) → [模拟反馈](../reward/simulator.py) → [优势计算](../training/advantages.py) → [GBPO 对齐](alignment/train.py)

## 查看结果

已有全量产物时，从[快速体验](guide.md#快速体验)开始。对齐模型在 `artifacts/onerec/v2/alignment/`，其中 `best.pt` 是按验证集选出的权重，`recommendations.json` 和 `evaluation.json` 分别保存第一条测试请求的推荐和整个测试集的评估。
