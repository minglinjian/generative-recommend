# HSTU 给已有候选打分

[返回 HSTU](../README.md) · [项目首页](../../README.md) · [数据字段与样本构造](../data/schema.md#排序样本)

一次请求里已经有 A、B、C 三件候选。哪件更可能被点击？如果更重视购买，顺序是否会变化？本模块结合历史为每件候选预测三种行为的概率，再按指定权重排序。

需要先从商品库寻找候选时，可先了解[向量生成](../retrieval/README.md)。两条路线可独立运行。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
hstu/ranking/
├── data/            # 曝光请求样本
│   ├── prepare.py   # 按请求准备曝光样本
│   └── dataset.py   # 将请求样本转换为模型输入
├── model.py         # 多目标排序模型
├── train.py         # 启动排序训练
├── epoch.py         # 按曝光候选更新模型
├── evaluate.py      # 评估固定曝光集
├── checkpoint.py    # 校验权重并恢复模型
└── export.py        # 为外部候选打分
```

成熟标签的[损失计算](../../common/ranking/losses.py)和[排序指标](../../common/ranking/metrics.py)与 MTGR、DIN 共用。
