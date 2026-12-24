# MTGR 让同一用户的多次请求共享历史

[项目首页](../README.md) · [数据字段与样本构造](data/schema.md)

用户上午点击过一件商品，下午再次打开应用。怎样在一次计算中处理两次请求，又保证上午的预测看不到下午的行为？MTGR 把同一用户的请求放在时间窗口里，按各自的曝光时刻读取历史。

输入包含商品属性、用户统计和待排序候选，输出是每件候选的点击、收藏和购买概率。本模块可以独立训练，也可以给 [DIN](../din/README.md) 提供[蒸馏](../distillation/README.md)信号。

## 从哪里开始

[完整实验](guide.md#最小完整示例) · [快速体验](guide.md#快速体验) · [算法原理与源码](theory.md)

## 代码组织

```text
mtgr/
├── data/              # 用户窗口与曝光样本
│   ├── synthetic.py   # 模拟曝光和扩展特征
│   ├── windows.py     # 构造用户窗口
│   ├── prepare.py     # 按曝光时点准备特征
│   └── dataset.py     # 加载用户窗口样本
├── schema.py          # 与 DIN 共享的特征协议
├── features.py        # 拟合并应用连续特征变换
├── tokenizer.py       # 编码用户、行为和候选特征
├── masking.py         # 构造动态混合注意力掩码
├── backbone.py        # 分组归一化与注意力计算
├── model.py           # 组装三目标精排模型
├── train.py           # 启动精排训练
├── epoch.py           # 按用户窗口更新模型
├── metrics.py         # 窗口候选评估与基线对照
├── inference.py       # 单请求窗口构造与候选打分
├── evaluate.py        # 评估已成熟的曝光标签
├── checkpoint.py      # 校验权重并恢复模型
└── export.py          # 加载权重并为单次请求打分
```
