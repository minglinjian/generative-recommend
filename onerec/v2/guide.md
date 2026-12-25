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

先按[共享指南](../guide.md#完整实验)安装依赖、生成商品目录和会话。两版共用同一份数据，已经生成过就从第 2 步开始。第 3、4 步需要内置模拟会话，程序默认读取 `simulator.txt` 中的用户画像和历史、`items.txt` 中的商品向量以及 `config.txt` 中的模拟配置。

## V2 监督训练与 GBPO

以下输出路径均相对于 `artifacts/onerec/v2/`。**监督训练（SFT）** 让模型学习历史会话中的展示顺序。**GBPO 对齐** 让模型根据模拟用户对新推荐的反馈，调整以后选中这些视频的概率。

```mermaid
flowchart TD
    A["筛选高奖励会话"] --> B["监督训练生成模型（SFT）"]
    B --> C["固定模型，独立检查模拟反馈"]
    C --> D["保存曝光记录和奖励统计"]
    B --> E["加载最佳监督权重"]
    subgraph GBPO["按批次进行 GBPO 对齐"]
        E --> F["采样一屏视频，保存采样概率"]
        F --> G["模拟观看、点赞和点踩，更新用户历史"]
        G --> H["计算每个视频的奖励和优势"]
        H --> I["根据优势更新模型，整批优势为零时跳过"]
        I -->|下一批| F
    end
    I -->|每轮结束| J["在验证集上评估，保存交叉熵最低的模型"]
```

**第 3 步和第 4 步都从第 2 步保存的模型开始。** 第 3 步方便单独检查奖励规则，可以跳过。第 4 步会重新生成推荐并收集反馈。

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

### 3. 独立验证奖励

固定监督模型，给每位有观看历史的模拟用户推荐一屏视频。下面的命令只记录反馈，不更新模型。奖励直接从观看行为计算，无需训练奖励网络。

```bash
python3 -m onerec.v2.reward.evaluate \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --output-dir artifacts/onerec/v2/reward
```

打开 `reward/exposures.jsonl`，同一行中下标相同的字段对应同一个视频。例如本地示例第一行的第一个视频可以这样读。

| 字段 | 示例值 | 含义 |
|---|---|---|
| `videos[0]` | 视频 93，片长 36 秒，观看 31 秒，已点赞 | 模拟用户对这次推荐的反应 |
| `percentiles[0]` | 约 0.867 | 该用户看过的同一片长分组的视频中，约 86.7% 的观看时长不超过 31 秒 |
| `dislikes[0]` | `false` | 用户没有点踩 |
| `advantages[0]` | `1` | 这次观看的奖励超过本批次的上四分位数，训练时鼓励模型推荐这个视频 |

[奖励函数](../reward/percentile.py)先把本次观看时长与**同一用户的历史**比较，得到分位数。再由[优势函数](../training/advantages.py)把这个分位数与**同一批次所有视频的分位数**比较。点踩一律记为 −1。未点踩时，严格超过批内第 75 百分位记为 +1，其余记为 0。点赞本身不会直接得到 +1。

检查 `reward/evaluation.json` 中 `positive + neutral + negative` 是否等于 `videos`。这些数量反映模拟反馈的分布，无法衡量真实用户的满意度。

### 4. 用模拟曝光反馈做 GBPO 对齐

#### 4.1 每批怎样收集反馈并更新模型

1. **生成推荐。** [采样函数](../training/policy.py)根据每位用户当前的观看历史生成一屏视频。视频编码由多个数字组成，程序把生成每个数字时选中它的概率保存在 `old` 中。
2. **收集反馈。** [模拟器](../reward/simulator.py)根据用户兴趣和推荐视频的相似度等因素模拟观看行为。整屏视频都打完分后，才把这次反馈加入用户历史，供下次推荐使用。
3. **确定更新方向。** [rollout](alignment/rollout.py)按第 3 步的规则为每个视频计算优势。+1 鼓励模型提高生成该视频编码的概率，−1 鼓励降低概率，0 不提供直接奖惩。
4. **重复使用这批反馈。** 每次更新前，模型都用曝光前的用户信息重新计算生成同一组编码的概率。[GBPO 损失](../training/losses.py)结合当前概率、采样时的概率和优势计算。更新期间，`old` 和优势保持不变。下一批才用更新后的模型重新采样。

#### 4.2 运行三轮并检查结果

`--epochs 3` 表示遍历模拟用户三轮，每轮给每位用户推荐一屏。`--updates 2` 表示每批曝光用于两次参数更新。整批优势都为 0 时跳过该批。

```bash
python3 -m onerec.v2.alignment.train \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --epochs 3 --updates 2 \
  --output-dir artifacts/onerec/v2/alignment
```

训练结束后，检查三类产物。

- **曝光记录**　打开 `alignment/exposures-1.jsonl`，按第 3 步的方法查看单个视频的反馈。在 `exposures-2.jsonl` 中找到相同的 `user_id`，比较两轮的观看历史和推荐列表。
- **训练记录**　查看 `alignment/history.jsonl`。每行记录一轮的结果，`positive` 和 `negative` 统计正、负优势的视频数，`updates` 统计实际更新参数的次数，`loss` 是这些更新的平均损失。
- **最佳权重**　[训练程序](alignment/train.py)按验证集的 `validation.token_ce` 选择 `alignment/best.pt`。例如本地示例三轮的值依次约为 1.720、1.746、1.749，因此最终推理用的是第一轮权重。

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

**怎样重跑实验？** 给要重跑的命令指定新的 `--output-dir`。例如监督训练改用 `artifacts/onerec/v2/sft-run2` 后，第 3、4 步的 `--checkpoint` 都要改成 `artifacts/onerec/v2/sft-run2/best.pt`。对齐输出位置变化时，同步修改评估和推理的 `--checkpoint`。

**为什么没有奖励权重？** 奖励由历史观看时长分布计算。第 3 步只保存曝光记录和统计，第 4 步加载第 2 步的生成模型。

**为什么某一批没有更新？** 先看这一批的 `advantages`。所有视频的优势都为零时，GBPO 跳过该批。分位数大量并列或者历史桶为空时可能出现这种情况。

输出目录非空、训练样本不足或权重与目录不匹配时，见[共享排查步骤](../guide.md#常见问题)。
