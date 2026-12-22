# HSTU 如何从下一次点击学习两组向量？

[模块介绍](README.md) · [实验指南](guide.md) · [数据字段与样本构造](../data/schema.md#召回样本)

10:00 用户看到 A 和 B，10:02 点击 B，10:05 收藏 B。以 10:02 的点击为目标时，10:00 的曝光可以作为输入，10:02 的点击和 10:05 的收藏都不能进入这条历史。

这个例子也说明了评估边界。模型可能已经见过目标商品的曝光，因此这里衡量的是曝光后的点击预测能力。

## 从相似度到训练损失

[模型](model.py) 用[共享骨干](../theory.md)编码可见历史，得到用户向量。商品通过自己的编码路径得到商品向量。两边都归一化后，点积就等于余弦相似度。

假设用户向量为 (1, 0)，商品 A 和 B 的单位向量分别为 (0.6, 0.8) 和 (0.8, 0.6)。两个点积是 0.6 和 0.8，B 排在前面。训练将点积除以正温度，再在全商品库上计算 softmax 和目标 B 的交叉熵。温度改变概率的集中程度，不改变商品次序。

验证时若两次点击目标分别排第 1、第 4，平均倒数排名 MRR 为 (1 + 1/4) / 2 = 0.625。导出时只保存向量与映射，点积排序不需要先计算概率。

## 哪些商品在竞争？

排序只在给定候选内比较，召回的全量 softmax 让目标商品与库中所有其他商品竞争。未点击的商品也进入分母，其中可能有用户从未见过的商品，不能把它们都解释为明确的负反馈。计算量和内存需求随商品数线性增长。

每次点击单独形成一个目标，重复消费也保留。同秒的多个点击共用同一段更早的历史，详见[召回样本](../data/schema.md#召回样本)。模型不接收未来的点击时间。空历史用时间为零的 START 标记表示。

## 源码阅读顺序

- `hstu/backbone.py`：排序与召回共享的 dense HSTUBlock，不共享训练权重。
- `hstu/retrieval/data/prepare.py`：固定点击目标的位置及时间归属，将可见历史和目标商品一起写入各切分。
- `hstu/retrieval/data/dataset.py`：按需截取历史、索引转换与批次。
- `model.py`：用户编码、商品编码、归一化点积及温度缩放。
- [训练调度](train.py) 调用[单轮更新](epoch.py)，按[全库分类评估](evaluate.py) 的验证交叉熵选模。
- `export.py`：独立重载及向量导出。
- `hstu.data.events`：复用 ItemIndex、EventLog；`common`：复用输出目录与推理模式管理。

## 参考

[Meta 官方实现](https://github.com/meta-recsys/generative-recommenders)及其 [MovieLens 配置](https://github.com/meta-recsys/generative-recommenders/blob/main/configs/ml-1m/hstu-sampled-softmax-n128-final.gin)提供 HSTU、归一化向量与点积训练的参考。官方采用 sampled softmax；本项目先用全量 softmax 建立小规模正确性基准，不声称复现工业吞吐或论文结果。
