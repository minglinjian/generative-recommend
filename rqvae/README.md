# RQ-VAE 把商品向量变成语义 ID

[项目首页](../README.md) · [数据字段与样本构造](../common/items/schema.md)

一件商品可能用上百个浮点数表示。怎样让生成模型像预测词一样预测商品？RQ-VAE 用几级离散编码表示商品，同时学习从编码还原原向量。

本模块从模拟向量开始，输出商品与语义 ID（SID）的对应目录。拿到目录后，可以用 [TIGER](../tiger/README.md) 预测下一件商品，或用 [OneRec](../onerec/README.md) 生成整组推荐。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
rqvae/
├── data/            # 商品数据准备
│   └── prepare.py   # 调用共享商品准备流程
├── model.py         # 编码、残差量化与解码
├── epoch.py         # 联合优化重构、码本和承诺损失
├── train.py         # 训练量化自编码器
├── evaluate.py      # 评估重构和量化效果
├── metrics.py       # 统计语义 ID 的使用情况
├── checkpoint.py    # 校验权重并恢复模型
└── export.py        # 导出商品语义 ID
```
