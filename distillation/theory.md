# 学生能从教师的哪些判断中学习？

[模块介绍](README.md) · [实验指南](guide.md) · [数据字段与样本构造](../mtgr/data/schema.md)

一次请求展示咖啡豆、滤纸和水杯，用户只点击咖啡豆。单看点击标签，后两件商品的结果都是 0。假设教师给它们的点击概率分别为 0.4 和 0.05，学生就多了一条线索，教师认为滤纸比水杯更接近这次兴趣。

## 三种方法分别传递什么？

- **分数蒸馏**逐件、逐任务比较概率。教师认为滤纸有 0.4 的点击概率，学生只给 0.1，两者的差距就会提供训练信号。
- **特征蒸馏**比较预测之前的候选表示。学生先通过投影匹配教师维度。若教师向量是 (2, 0)，学生是 (1, 0)，它们方向相同，余弦损失为零，均方误差仍为 0.5。
- **关系蒸馏**比较同一请求内的排序分布。每件商品先取三种概率的平均分，再在三件商品之间归一化。其他请求中的商品不会进入这次比较。

## 哪个维度可以做 softmax？

同一商品既能被点击又能被购买，因此三个任务分别建模。关系蒸馏中的 softmax 沿候选维计算。下表对应[损失函数](losses.py)，T 表示温度。

| 方法 | BCE 之外的损失 |
|---|---|
| logit | 每候选、每任务的 Bernoulli KL，Teacher → Student；sigmoid(logit/T)，乘 T² |
| feature/mse | Student 融合表示经线性投影，与 Teacher 最后一层候选 Token 表示做 MSE |
| feature/cosine | 同一投影表示的 1−余弦相似度，epsilon=1e-8 |
| relation | 同请求候选三任务概率均值，经候选维 softmax(score/T) 后计算 Teacher → Student KL，乘 T² |

总损失为成熟标签 BCE + `weight` × 蒸馏项。BCE 沿用每任务有效标签均值、再对有效任务等权平均。蒸馏使用训练切分所有有效曝光候选，不读取未成熟标签；完全无成熟标签的 batch 仍可蒸馏。关系损失每请求求和、再对有效请求平均，单候选请求跳过并计数；没有有效列表时关系项为可微零值。

若整个批次没有成熟标签，且未启用蒸馏、蒸馏权重为零或关系蒸馏中所有请求都只有一个候选，则跳过优化器更新，计入 `skipped_batches`。这样可以避免 AdamW 在没有监督信号时仍通过动量或权重衰减修改参数。`steps` 只统计实际更新次数。

三任务之间不能做分类 softmax。综合排序的概率均值范围较窄，温度应独立验证，不机械沿用 logit 的温度。Feature MSE 保留 Teacher 表示尺度，Cosine 关注方向，两者权重需分别选择。

## 教师如何保持固定？

Teacher 使用 eval/no_grad/冻结参数；教师和学生复用同一份已编码窗口和特征统计。Teacher 与 Student 使用同一输入批次、同一候选位置，避免展开后错配。Student checkpoint 保存可独立推理的参数及训练配置；Feature 投影参数单独记录，推理不加载 Teacher 或投影头。

[训练入口](train.py) 冻结教师、对齐数据并按验证 BCE 选模。[单轮训练](epoch.py) 组织候选和监督信号，调用[蒸馏损失](losses.py) 更新学生模型。[推理计时](benchmark.py) 在选模结束后使用同一个请求比较师生模型。

参考：[mdistiller KD](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/KD.py)、[FitNet](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/FitNet.py)。这里只借鉴蒸馏计算与投影思路，二分类及请求内排序按本项目业务适配。
