# HSTU 候选排序实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../data/schema.md#排序样本)

首次运行请先[安装依赖](../../README.md#环境准备)，再从[最小完整示例](#最小完整示例)开始。已有产物可直接体验，重跑请按[目录约定](../../README.md#本地产物)换用新路径。

## 快速体验

已有模型时，用[示例请求](../../examples/hstu/ranking/request.txt)直接打分。检查返回的 ID 是否来自请求中的候选，再比较三个概率和综合分数。

```bash
python3 -m hstu.ranking.export --checkpoint artifacts/hstu/ranking/model/best.pt \
  --request examples/hstu/ranking/request.txt
```

## 最小完整示例

先按 [HSTU 指南](../guide.md#最小完整示例) 生成共享日志。已有 `artifacts/hstu/shared/events/` 时直接复用。

### 1. 把曝光请求整理为样本

```bash
python3 -m hstu.ranking.data.prepare \
  --items artifacts/hstu/shared/events/items.txt \
  --requests artifacts/hstu/shared/events/requests.txt \
  --feedback artifacts/hstu/shared/events/feedback.txt \
  --meta-file artifacts/hstu/shared/events/meta.txt \
  --output-dir artifacts/hstu/ranking/data
```

检查 `data/train.txt` 中相同 `request_id` 的行。每个候选占一行，包含历史、商品、三项标签和成熟掩码。

### 2. 训练三目标预测模型，按请求内排序效果选模

假设一条请求同时曝光 A 和 B。[排序模型](model.py)分别读取「请求前历史 + A」和「同一历史 + B」，各输出点击、收藏、购买三个预测值。

- **更新参数时**，[损失函数](../../common/ranking/losses.py)用 `mask` 排除观察期尚未结束的标签。每个目标先对有效标签求平均二元交叉熵（BCE），再对有监督的目标等权平均。
- **验证选模时**，用 `--weights` 合并三项概率，为同一请求的候选排序。验证集综合 NDCG@10 最高的一轮保存为 `best.pt`。调整排序权重可能改变选中的轮次，训练 BCE 的计算保持不变。

```bash
python3 -m hstu.ranking.train \
  --train-file artifacts/hstu/ranking/data/train.txt \
  --validation-file artifacts/hstu/ranking/data/validation.txt \
  --output-dir artifacts/hstu/ranking/model --epochs 3
```

在 `model/history.jsonl` 对照逐轮训练损失和验证结果。`model/summary.json` 记录最佳验证结果。第 3 步单独计算测试指标。

### 3. 导出单次排序并评估测试集

```bash
mkdir -p artifacts/hstu/ranking/output
python3 -m hstu.ranking.export --checkpoint artifacts/hstu/ranking/model/best.pt \
  --request examples/hstu/ranking/request.txt \
  > artifacts/hstu/ranking/output/scores.json
python3 -m hstu.ranking.evaluate --checkpoint artifacts/hstu/ranking/model/best.pt \
  --test-file artifacts/hstu/ranking/data/test.txt \
  > artifacts/hstu/ranking/output/evaluation.json
```

独立评估默认计算测试集指标，使用 `--split validation` 可改为验证集。只需指定所选切分的路径，输入配置从所选样本所在目录读取。

`>` 会覆盖同名 JSON 报告；重复实验时请更换报告或实验目录。

`scores.json` 为候选 ID、三概率和加权分数；`evaluation.json` 包含模型与训练标签拟合的商品反馈率基线。分类指标 AUC 衡量正负例区分能力，LogLoss 衡量概率预测误差；请求级 NDCG 只在曝光候选内计算。没有有效正负类或正收益请求时，部分指标为 `null`，不应当作零。

## 数据、参数与推理输入

真实日志按[共享数据协议](../data/schema.md#导入自己的日志) 导入，准备命令改用对应的四个原始日志文件和新输出目录。排序按曝光请求时间切分，未成熟标签全部掩码，包括已经出现的正反馈。模型训练使用成熟标签的二元交叉熵（BCE）。

`--max-history` 默认 20，按事件数截取严格早于请求的历史；修改长度时重新准备数据。`--weights` 依次控制点击/收藏/购买的排序收益权重，不改变训练 BCE；其他参数见 `python3 -m hstu.ranking.train --help`。

推理输入是一行 JSON，包含 `timestamp`、`history`、`candidates`，无需标签。格式与已知商品要求见[推理示例](../../examples/hstu/README.md)。输出概率是模型估计，合成结果用于验证流程，不代表真实业务效果。

修改组批逻辑后，可运行[批次诊断](../guide.md#可选的批次诊断)。
