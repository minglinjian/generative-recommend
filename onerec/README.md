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

先[准备共享会话](guide.md#完整实验)，再按上表选择版本。两版只需准备一次数据。训练完成后可在同一测试集上做[多模型对照](guide.md#多模型对照)。

想理解模型怎样逐位生成一屏视频，先读[列表生成原理](theory.md)。具体字段见[数据协议](data/schema.md)，组批与参数更新见[训练代码导读](guide.md#从哪里读训练代码)。

## 代码组织

代码按依赖方向分层，自底向上单向引用，读者沿导入方向阅读。

```
onerec/
├── data/                 # 样本与特征协议、模拟与准备（schema.py 为协议总入口）
├── features/             # 特征编码器与批次组装（只依赖 data 与公共库）
├── modules/              # 模型组件
│   ├── base.py           # OneRecBase 模型基类
│   ├── decoder.py        # ContextProcessor、LazyBlock
│   ├── moe.py            # SparseMoE、BalancedMoE
│   └── generation.py     # 列表生成器
├── reward/               # 奖励计算
│   ├── model.py          # 列表奖励模型
│   ├── simulator.py      # 用户反馈模拟器
│   └── percentile.py     # 观看时长分位数
├── training/             # 训练与对齐
│   ├── supervised.py     # 监督训练流程
│   ├── config.py         # 共享模型配置与梯度裁剪上限
│   ├── metrics.py        # 会话指标累积与验证
│   ├── policy.py         # 策略采样与重放
│   ├── advantages.py     # 逐视频优势计算
│   ├── losses.py         # NTP、DPO、GBPO 损失
│   ├── checkpoint.py     # 权重保存路径与模型恢复
│   └── cli.py            # 公共命令行参数
├── v1/                   # V1 模型组装、奖励模型训练与 IPA 对齐
├── v2/                   # V2 模型组装、模拟反馈验证与 GBPO 对齐
└── eval/                 # 评估、推理导出、对照实验与列表指标
```

- 独立组件按职责组织，由各版本的模型和训练流程组合调用。共享层仅在 `training/checkpoint.py` 中导入具体版本的模型，用于按架构恢复权重。
- `eval/benchmark.py` 是对照实验入口，会读取 TIGER 模块的训练实现，不属于推荐模型链路。
- 数据准备与特征编码的分工见 [data/schema.md](data/schema.md) 的"特征分桶协议"一节。
