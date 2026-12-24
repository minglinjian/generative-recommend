# RQ-KMeans 逐层聚类生成语义 ID

[项目首页](../README.md) · [数据字段与样本构造](../common/items/schema.md)

如果已有商品向量，可以直接聚类，给每件商品分配一串码字编号。RQ-KMeans 在每一层尝试让更多聚类中心得到使用，再用下一层描述剩余误差。

它与 [RQ-VAE](../rqvae/README.md) 是两条独立的编码路线。两者的目录格式相同，具体编码由各自的码本决定。任选一套目录和配套商品向量，就能准备 [TIGER](../tiger/guide.md) 或 [OneRec](../onerec/guide.md) 的数据。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
rqkmeans/
├── data/            # 商品数据准备
│   └── prepare.py   # 调用共享商品准备流程
├── model.py         # 逐层聚类并编码残差
├── sinkhorn.py      # 在对数域求解平衡分配
├── train.py         # 拟合聚类中心与平衡偏置
├── evaluate.py      # 按切分评估语义 ID
├── metrics.py       # 统计语义 ID 的使用情况
├── checkpoint.py    # 校验权重并恢复模型
└── export.py        # 导出商品语义 ID
```
