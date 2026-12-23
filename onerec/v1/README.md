# OneRec V1 学习整屏偏好

[完整实验](guide.md) · [算法原理](theory.md) · [奖励机制](reward/README.md) · [模块首页](../README.md)

编码器整合用户画像和观看历史，解码器按顺序预测视频的 SID。先训练 MoE 生成模型，再用奖励模型给候选列表排序。每轮 IPA 都重新采样偏好对，联合优化下一码位预测和 DPO。

## 代码组织

```text
onerec/v1/
├── model.py             # 组装编码器与解码器
├── train.py             # 配置并启动监督训练
├── reward/              # 奖励实验入口
└── alignment/           # 策略对齐流程
    ├── preferences.py   # 构造偏好对
    ├── epoch.py         # 按偏好对更新模型
    └── train.py         # 启动 IPA 对齐
```

[监督训练](train.py) → [奖励模型](../reward/model.py) → [偏好对构建](alignment/preferences.py) → [IPA 对齐](alignment/train.py)

## 查看结果

已有全量产物时，从[快速体验](guide.md#快速体验)开始。对齐模型在 `artifacts/onerec/v1/alignment/`，其中 `best.pt` 是按验证集选出的权重，`recommendations.json` 和 `evaluation.json` 分别保存第一条测试请求的推荐和整个测试集的评估。
