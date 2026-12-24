# DIN 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../mtgr/data/schema.md)

首次运行请先[安装依赖](../README.md#环境准备)，再从[最小完整示例](#最小完整示例)开始。已有产物可直接体验，重跑请按[目录约定](../README.md#本地产物)换用新路径。

## 快速体验

已有基线模型时，用下面的命令读取[示例请求](../examples/mtgr/request.txt)。先看第一项的 `item_id` 和 `probabilities`，再将三个概率取平均，与 `score` 核对。

```bash
python3 -m din.export --checkpoint artifacts/din/baseline/best.pt \
  --request examples/mtgr/request.txt
```

## 最小完整示例

先完成 [MTGR 指南第 1 步](../mtgr/guide.md#1-准备共享数据)，确保 `artifacts/mtgr/data/config.txt` 已生成。已有数据可直接复用。本实验只训练 DIN，不需要 MTGR 权重。

### 1. 训练独立基线

[DIN](model.py)对同一请求的每件候选分别计算兴趣向量。例如，面对一件运动鞋和一本书，模型会用两个候选分别给同一段历史中的行为打权重，再加权汇总。空历史对应零兴趣向量。最后结合候选特征和用户属性，预测点击、收藏、购买。

`din.train` 通过[监督训练](train.py)更新模型。只用成熟标签计算二元交叉熵（BCE），按验证集 BCE 最低选模。

```bash
python3 -m din.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --output-dir artifacts/din/baseline --epochs 3
```

检查 `artifacts/din/baseline` 中的 `history.jsonl` 和 `best.pt`。每轮的 `training_loss` 和 `valid_counts` 按点击、收藏、购买的顺序记录平均损失和成熟标签数。`skipped_batches` 记录没有成熟标签的批次数。`summary.json` 记录最佳轮次和验证结果。第 2 步单独计算测试指标。后续比较蒸馏效果时保留这份基线，学生从头训练。

### 2. 在测试集评估

```bash
python3 -m din.evaluate --checkpoint artifacts/din/baseline/best.pt \
  --test-file artifacts/mtgr/data/test.txt
```

按点击、收藏、购买分别查看有效标签数、AUC 和 LogLoss。AUC 衡量区分正负例的能力，LogLoss 衡量预测概率与标签之间的误差。

### 3. 对新请求排序

```bash
python3 -m din.export --checkpoint artifacts/din/baseline/best.pt \
  --request examples/mtgr/request.txt
```

核对输出商品是否都来自请求中的候选。示例使用空历史；要观察兴趣变化，可在同一请求中添加一条更早的已知商品行为，保持候选顺序不变，对比同一商品的概率。

## 更换输入

按 [MTGR 推理协议](../mtgr/data/schema.md#单请求推理) 构造一行 JSON。历史时间严格早于请求时间，候选与五维特征逐行对应。修改历史时也要检查用户统计和交叉特征是否符合对应时点。

模型只认训练时的商品目录。离线评估还需原来的准备目录。若要比较蒸馏前后的输出，继续看[蒸馏实验](../distillation/guide.md)。
