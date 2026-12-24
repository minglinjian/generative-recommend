# TIGER 根据历史生成下一件商品

[项目首页](../README.md) · [数据字段与样本构造](data/schema.md)

用户依次看过几件商品，接下来可能对哪一件感兴趣？TIGER 将历史商品转成语义 ID，逐位预测下一件商品的编码，再从目录中查回商品。

先用 [RQ-VAE](../rqvae/guide.md) 或 [RQ-KMeans](../rqkmeans/guide.md) 生成商品目录。一次搜索可以保留多条候选，每条对应一件商品。想让模型同时考虑整组商品的排列，继续看 [OneRec](../onerec/README.md)。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
tiger/
├── data/              # 下一商品预测样本
│   ├── schema.py      # 样本与推理结果协议
│   ├── synthetic.py   # 模拟商品交互
│   ├── sequences.py   # 构造历史与下一商品目标
│   ├── prepare.py     # 绑定语义目录并准备样本
│   └── dataset.py     # 读取已编码的序列
├── model.py           # 逐码位预测商品语义 ID
├── generation.py      # 按商品目录约束生成
├── baselines.py       # 按训练前缀统计热门商品
├── metrics.py         # 计算商品级推荐指标
├── train.py           # 启动推荐模型训练
├── epoch.py           # 使用右移的真实码字训练
├── evaluate.py        # 评估下一商品推荐效果
├── checkpoint.py      # 校验权重并恢复模型
└── export.py          # 加载模型并导出推荐列表
```
