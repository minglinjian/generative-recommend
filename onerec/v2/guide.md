# OneRec V2 实验指南

[版本介绍](README.md) · [算法原理](theory.md) · [奖励说明](reward/README.md) · [数据协议](../data/schema.md)

已有全量产物时可直接推理。第一次运行请从[完整实验](#完整实验)开始。所有命令都在项目根目录执行。

## 快速体验

```bash
# V2 经过 GBPO 对齐
python3 -m onerec.eval.export \
  --checkpoint artifacts/onerec/v2/alignment/best.pt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

先看输出中 `recommendations` 的第一项。`items` 给出从左到右的展示顺序，`score` 越大，模型越倾向于生成这份列表。每一项都是一份完整方案，展示时取第一份即可。

推理统一使用 `--request` 提供请求。`--filter-history` 可排除已观看商品。

## 完整实验

### 1. 准备会话数据

先按[共享指南](../guide.md#完整实验)安装依赖、生成商品目录和会话。两版共用同一份数据，已经生成过就从第 2 步开始。以下输出路径均相对于 `artifacts/onerec/v2/`。监督训练学习历史展示顺序，GBPO 根据已曝光视频的反馈调整其生成概率。

### 2. 监督训练

使用奖励达到 `--min-reward`（默认 0.4）的会话学习实际展示顺序。这里用两层解码器共享历史键值，每个位置从四个专家中选两个。

```bash
python3 -m onerec.v2.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --num-layers 2 --experts 4 --top-k 2 \
  --output-dir artifacts/onerec/v2/sft
```

打开 `sft/history.jsonl`，比较各轮的 `validation.token_ce`。它衡量模型预测下一个视频编码时的误差，最低值对应的权重保存在 `sft/best.pt`。想先看一屏推荐，可以把[快速体验](#快速体验)中的权重文件换成 `artifacts/onerec/v2/sft/best.pt`。

### 3. 离线 GBPO 对齐

第 1 步生成的 `exposures.jsonl` 保留全部有效训练曝光，包括未达到监督奖励阈值的会话。每一屏都带有当时的观看反馈、点踩和历史概率。真实数据须符合[历史曝光协议](../data/schema.md#v2-历史曝光日志)。

训练从监督权重开始，按日志原顺序分批，使用曝光前的上下文重算实际展示视频的码位概率。[GBPO 损失](../training/losses.py)使用当前概率、固定的历史概率和批内优势。整批优势均为零时跳过该批。

```bash
python3 -m onerec.v2.alignment.train \
  --train-file artifacts/onerec/shared/data/exposures.jsonl \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --epochs 3 --updates 2 \
  --output-dir artifacts/onerec/v2/alignment
```

训练结束后，检查两类产物。

- **训练记录**　查看 `alignment/history.jsonl`。每行记录一轮的结果，`positive` 和 `negative` 统计正、负优势的视频数，`updates` 统计实际更新参数的次数，`loss` 是这些更新的平均损失。
- **最佳权重**　[训练程序](alignment/train.py)按验证集的 `validation.token_ce` 选择 `alignment/best.pt`。在 `alignment/history.jsonl` 中查看各轮记录，验证损失最低的一轮用于推理。

### 4. 评估

先检查对齐模型的测试集指标。将权重路径中的 `alignment` 换成 `sft`，可比较监督模型和对齐模型。

指标含义和检查顺序见[列表评估指标](../guide.md#评估指标)。

```bash
python3 -m onerec.eval.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --items artifacts/onerec/shared/data/items.txt \
  --checkpoint artifacts/onerec/v2/alignment/best.pt
```

### 5. 推理

按[快速体验](#快速体验)加载对齐权重，用第一条测试请求核对展示顺序。

## 可选检查奖励分布

独立检查奖励分布时，只需日志和商品目录。

```bash
python3 -m onerec.v2.reward.evaluate \
  --train-file artifacts/onerec/shared/data/exposures.jsonl \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --output-dir artifacts/onerec/v2/reward
```

打开 `reward/exposures.jsonl`，同一行中下标相同的字段对应同一个视频。

[奖励函数](../reward/percentile.py)先把本次观看时长与**同一用户的历史**比较，得到分位数。再由[优势函数](../training/advantages.py)把这个分位数与**同一批次所有视频的分位数**比较。点踩一律记为 −1。未点踩时，严格超过批内第 75 百分位记为 +1，其余记为 0。点赞本身不会直接得到 +1。

检查 `reward/evaluation.json` 中 `positive + neutral + negative` 是否等于 `videos`。这些数量反映模拟反馈的分布，无法衡量真实用户的满意度。

## 常用调整

- `--kv-heads` 必须整除 `--nhead`。用 `--bias-step 0` 可以关闭专家偏置更新。
- 奖励检查和对齐使用相同批大小才能复现相同优势。
- `--epochs` 控制遍历固定日志的轮数，`--updates` 控制每批更新次数。整批优势为零时跳过更新。

## 常见问题

**怎样重跑实验？** 给要重跑的命令指定新的 `--output-dir`。例如监督训练改用 `artifacts/onerec/v2/sft-run2` 后，第 3 步的 `--checkpoint` 要改成 `artifacts/onerec/v2/sft-run2/best.pt`。若更改共享数据目录，同步修改后续命令中所有指向该目录的路径。对齐输出位置变化时，同步修改评估和推理的 `--checkpoint`。

**为什么没有奖励权重？** 奖励由历史观看时长分布计算。奖励评估只保存曝光记录和统计，第 3 步加载第 2 步的生成模型。

**为什么某一批没有更新？** 先看这一批的 `advantages`。所有视频的优势都为零时，GBPO 跳过该批。分位数大量并列或者历史桶为空时可能出现这种情况。

输出目录非空、训练样本不足或权重与目录不匹配时，见[共享排查步骤](../guide.md#常见问题)。
