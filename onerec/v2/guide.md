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

先按[共享指南](../guide.md#完整实验)安装依赖、生成商品目录和会话。已有配套的 `artifacts/onerec/shared/data/` 可直接从第 2 步开始。两版共用这份数据。

## 训练流程

```mermaid
flowchart TD
    A["成熟的训练会话"] --> B["筛选高奖励列表并监督训练"]
    B --> C["按当前策略采样一屏视频"]
    C --> D["模拟曝光，计算观看时长分位数与点踩"]
    D --> E["计算批内优势"]
    E --> F["GBPO 更新模型"]
    F -->|下一轮| C
    F --> G["按验证集交叉熵选模"]
```

以下目录均相对于 `artifacts/onerec/v2/`。模拟奖励和 GBPO 需要内置模拟会话。

## 2. 监督训练

使用奖励达到 `--min-reward`（默认 0.4）的会话学习实际展示顺序。这里用两层解码器共享历史键值，每个位置从四个专家中选两个。

```bash
python3 -m onerec.v2.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --num-layers 2 --experts 4 --top-k 2 \
  --output-dir artifacts/onerec/v2/sft
```

查看 `sft/history.jsonl` 中的 `validation.token_ce`，最低值对应 `sft/best.pt`。只想看监督模型的推荐时，可将[推理](#6-推理)命令中的两个 `alignment` 都替换为 `sft`。

## 3. 独立验证奖励

固定监督模型，给每位有观看历史的模拟用户推荐一屏视频。下面的命令只记录反馈，不更新模型。奖励直接从观看行为计算，无需训练奖励网络。

```bash
python3 -m onerec.v2.reward.evaluate \
  --simulation-dir artifacts/onerec/shared/data \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --output-dir artifacts/onerec/v2/reward
```

打开 `reward/exposures.jsonl`，按相同下标对照 `videos`、`percentiles`、`dislikes` 和 `advantages`。例如分位数 0.9 表示同一用户在相似片长的历史中，有 90% 的观看时长小于或等于这次。批内严格高于第 75 百分位的奖励得到 +1，点踩优先记为 −1，其余为 0。

检查 `reward/evaluation.json` 中 `positive + neutral + negative` 是否等于 `videos`。这里统计的是模拟反馈分布，不能据此推断真实用户的满意度。

## 4. 用模拟曝光反馈做 GBPO 对齐

对齐从监督权重重新开始，每轮按当前策略生成列表。第 3 步的文件仅用于检查，训练时会重新模拟反馈。

```bash
python3 -m onerec.v2.alignment.train \
  --simulation-dir artifacts/onerec/shared/data \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --epochs 3 --updates 2 \
  --output-dir artifacts/onerec/v2/alignment
```

每轮向模拟用户展示新列表，每批曝光最多更新两次。打开 `alignment/exposures-1.jsonl` 查看每条视频得到的反馈，再对照 `alignment/history.jsonl` 检查实际更新次数。详见 [V2 的奖励计算与结果解读](theory.md)。

## 5. 评估

先检查对齐模型的测试集指标。将权重路径中的 `alignment` 换成 `sft`，可比较监督模型和对齐模型。

指标含义和检查顺序见[列表评估指标](../guide.md#评估指标)。

```bash
python3 -m onerec.eval.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --items artifacts/onerec/shared/data/items.txt \
  --checkpoint artifacts/onerec/v2/alignment/best.pt
```

## 6. 推理

按[快速体验](#快速体验)加载对齐权重，用第一条测试请求核对展示顺序。

## 常用调整

- `--kv-heads` 必须整除 `--nhead`。用 `--bias-step 0` 可以关闭专家偏置更新。
- 奖励验证与对齐的 `--dislike-rate` 默认为 0.3。比较首批曝光时保持种子、批大小、权重和模拟参数一致。
- `--epochs` 控制曝光轮数，`--updates` 控制每批更新次数。整批优势为零时跳过更新。

## 常见问题

**为什么没有奖励权重？** 奖励由历史观看时长分布计算。第 3 步只保存曝光记录和统计，第 4 步加载第 2 步的生成模型。

**为什么某一批没有更新？** 先看这一批的 `advantages`。所有视频的优势都为零时，GBPO 跳过该批。分位数大量并列或者历史桶为空时可能出现这种情况。

输出目录非空、训练样本不足或权重与目录不匹配时，见[共享排查步骤](../guide.md#常见问题)。
