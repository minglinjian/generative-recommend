# OneRec 一次生成一组推荐

[返回项目首页](../README.md)

用户刚看完几条短视频，下一屏应该展示哪五条，又该怎样排列？快手提出的 OneRec 尝试用一个生成模型直接给出有序列表，把召回和排序放在一起学习。

如果你已经用过 [TIGER](../tiger/README.md)，可以从一个区别入手。TIGER 预测下一件商品，取分数最高的几个候选组成列表。**OneRec 生成第二件商品时，已经知道第一件选了什么。** 因此，即使五件商品完全相同，换个顺序也可能得到不同的评分。

## 选择实验路线

两版都从同一份商品目录和模拟会话开始。只想看模型生成一屏推荐，可以先跑 V1 的 Dense 示例。想观察用户看完这一屏后，反馈怎样影响下一轮训练，可以直接跑 V2。

| 阶段 | V1 | V2 |
|---|---|---|
| 处理用户历史 | 编码器建模画像、近期曝光和长期行为之间的关系 | 将三路特征转换为解码器各层共享的键和值 |
| 学习用户偏好 | 奖励模型对候选列表打分，IPA 迭代学习列表偏好 | 模拟用户逐条反馈，GBPO 根据观看时长等信号更新模型 |
| 完整实验 | [V1 实验指南](v1/guide.md) | [V2 实验指南](v2/guide.md) |
| 算法原理 | [列表生成与偏好学习](v1/theory.md) | [共享历史与模拟曝光](v2/theory.md) |
| 奖励 | [训练列表奖励模型](v1/reward/README.md) | [验证逐视频奖励](v2/reward/README.md) |

## 从哪里开始

- [V1 实验指南](v1/guide.md)和 [V2 实验指南](v2/guide.md)各自包含数据准备、训练、奖励验证、对齐、评估、推理和消融实验。只读其中一份就可以跑通对应版本。
- 同时跑两版时，共用[数据准备与跨版本对照](guide.md)中的会话。在 `artifacts/onerec/` 下，`shared/data/` 存放共享会话，`v1/` 和 `v2/` 分别存放各自的模型，`output/` 存放对照报告。
- 两版共用[数据协议](data/schema.md)、[用户特征](features/context.py)、[批次组装](features/batching.py)、[模型基类](modules/base.py)、[监督训练框架](training/supervised.py)、[列表生成](modules/generation.py)和[评估](eval/evaluate.py)。评估与推理根据权重选择模型，手动实验请显式指定配套目录和权重。

## 代码组织

代码按依赖方向分层，自底向上单向引用，读者沿导入方向阅读。

```
onerec/
├── data/          # 样本与特征协议、模拟与准备（schema.py 为协议总入口）
├── features/      # 特征编码器与批次组装（只依赖 data 与公共库）
├── modules/       # 共享组件：OneRecBase、稀疏专家与列表生成器（不依赖 v1/v2）
├── training/      # 共享训练框架：监督循环、CLI 参数与 checkpoint（不依赖 v1/v2）
├── v1/  v2/       # 各版本模型与实验，只 import 共享层，不互相 import
└── eval/          # 应用入口与评估工具：评估、推理导出、对照实验与列表指标
```

- **共享层不 import 版本层**，仅两个已声明的引用点：`training/checkpoint.py` 的模型注册中心（`restore` 按架构字段与配置一致性分发），以及 `training/supervised.py` 对 V2 专家偏置更新钩子 `balance_experts` 的调用。
- `eval/benchmark.py` 是对照实验入口，会读取 TIGER 模块的训练实现，不属于推荐模型链路。
- 数据准备与特征编码的分工见 [data/schema.md](data/schema.md) 的"特征分桶协议"一节。
