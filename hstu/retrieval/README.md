# HSTU 预测下一次点击并生成向量

[返回 HSTU](../README.md) · [项目首页](../../README.md) · [数据字段与样本构造](../data/schema.md#召回样本)

给定某一时刻之前的行为，这位用户接下来更可能点击哪件商品？模型把用户和商品映射到同一个向量空间，方便按相似程度寻找候选。

导出结果包含用户向量、商品向量和对应的 ID。在线向量索引需要另外构建。若手里已有候选，直接看[候选排序](../ranking/README.md)。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
hstu/retrieval/
├── data/            # 下一次点击样本
│   ├── prepare.py   # 按目标点击准备样本
│   └── dataset.py   # 加载点击样本与历史序列
├── model.py         # 根据历史生成用户表示
├── train.py         # 启动全库分类训练
├── epoch.py         # 按下一次点击更新模型
├── evaluate.py      # 验证全库分类损失
├── checkpoint.py    # 校验权重并恢复模型
└── export.py        # 导出用户和商品单位向量
```
