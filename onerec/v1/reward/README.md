# OneRec V1 奖励机制

奖励模型预测给定用户历史下整屏视频的平均奖励。训练使用[有效训练会话](../../data/schema.md#traintxtvalidationtxttesttxt)，包括监督生成模型筛掉的低反馈列表。模型按顺序读取候选视频，因此相同视频的不同排列也可能得到不同预测。

1. [训练](train.py)以均方误差拟合奖励，按验证集平均绝对误差保存 `reward/best.pt`。
2. [评估](evaluate.py)在测试集报告 MAE 和 MSE，数值越小，预测与日志记录越接近。
3. [偏好对构建](../alignment/preferences.py)冻结奖励模型，在同一请求下比较候选列表。分差未超过阈值时跳过该请求。

[完整训练与评估命令](../guide.md#3-训练奖励模型rm检查预测误差)

## 代码组织

```text
onerec/v1/reward/
├── train.py      # 训练列表奖励模型
└── evaluate.py   # 评估列表奖励预测
```
