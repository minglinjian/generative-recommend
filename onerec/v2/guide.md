# OneRec V2 实验指南

[版本介绍](README.md) · [算法原理](theory.md) · [奖励说明](reward/README.md) · [数据协议](../data/schema.md)

已有全量产物时可直接推理。第一次运行请从[完整实验](#完整实验)开始。所有命令都在项目根目录执行。

## 快速体验

```bash
# V2 经过 GBPO 对齐
python3 -m onerec.export \
  --checkpoint artifacts/onerec/v2/alignment/best.pt \
  --catalog artifacts/onerec/v2/alignment/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

先看输出中 `recommendations` 的第一项。`items` 给出从左到右的展示顺序，`score` 越大，模型越倾向于生成这份列表。每一项都是一份完整方案，展示时取第一份即可。

也可以把 `--request` 及路径替换为 `--history 0 1 2`。只有 ID 时，完整模型将它们作为近期商品，缺失的画像和行为字段用未知值，长期窗口为空。`--filter-history` 可排除已观看商品。

## 完整实验

在项目根目录执行，默认使用 CPU。已有 Python 3.9 或更高版本及项目依赖时跳过安装。

```bash
python3 -m venv /tmp/generative-recommend-venv
source /tmp/generative-recommend-venv/bin/activate
python3 -m pip install -e '.[dev]'
```

### 1. 准备会话数据

V1 和 V2 只需准备一次数据。如果 `artifacts/onerec/shared/data/` 已有配套模拟会话，跳过整个第 1 步。

**准备商品目录。** 如果已有同一批商品的 `artifacts/rqkmeans/data/items.txt` 和 `artifacts/rqkmeans/output/catalog.json`，跳过下面这组命令。也可以用 RQ-VAE 导出的配套向量和目录替换这两个输入。

```bash
python3 -m rqkmeans.data.prepare --output-dir artifacts/rqkmeans/data --n-items 320
python3 -m common.sample_checks artifacts/rqkmeans/data
python3 -m rqkmeans.train \
  --train-file artifacts/rqkmeans/data/train.txt \
  --validation-file artifacts/rqkmeans/data/validation.txt \
  --test-file artifacts/rqkmeans/data/test.txt \
  --output-dir artifacts/rqkmeans/model --codebook-size 4 --iterations 5
python3 -m rqkmeans.export --checkpoint artifacts/rqkmeans/model/model.pt --data artifacts/rqkmeans/data/items.txt --output-dir artifacts/rqkmeans/output
```

**生成模拟会话。** 同一批商品只需运行一次。

```bash
python3 -m onerec.data.prepare \
  --catalog artifacts/rqkmeans/output/catalog.json \
  --items artifacts/rqkmeans/data/items.txt \
  --output-dir artifacts/onerec/shared/data
```

打开 `shared/data/sessions.txt` 看第一行。默认每次请求展示 5 个视频，每个视频都有观看时长和点赞记录。再看 `shared/data/meta.txt` 的 `counts`，训练、验证、测试三份样本都应非空。后续步骤共用这份数据。想知道一行样本如何对应用户历史和目标列表，可以跟着[测试集第一条样本](../data/schema.md#还原一次测试请求)看。

`train.txt`、`validation.txt` 和 `test.txt` 保存各阶段的目标列表和历史截止位置，程序从 `sequences.txt` 截取历史。加载时读取序列文件同目录的 `meta.txt`、`users.txt` 以及本阶段指定的切分。监督训练直接读取准备好的样本，列表评估通过 `--items` 读取商品向量。训练不会用测试样本更新模型。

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
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --num-layers 2 --experts 4 --top-k 2 \
  --output-dir artifacts/onerec/v2/sft
```

查看 `sft/history.jsonl` 中的 `validation.token_ce`，最低值对应 `sft/best.pt`。只想看监督模型的推荐时，可将[推理](#6-推理)命令中的两个 `alignment` 都替换为 `sft`。

## 3. 独立验证奖励

固定监督模型，给每位有观看历史的模拟用户推荐一屏视频。下面的命令只记录反馈，不更新模型。奖励直接从观看行为计算，无需训练奖励网络。

```bash
python3 -m onerec.v2.reward.evaluate \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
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
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v2/sft/best.pt \
  --epochs 3 --updates 2 \
  --output-dir artifacts/onerec/v2/alignment
```

每轮向模拟用户展示新列表，每批曝光最多更新两次。打开 `alignment/exposures-1.jsonl` 查看每条视频得到的反馈，再对照 `alignment/history.jsonl` 检查实际更新次数。详见 [V2 的奖励计算与结果解读](theory.md)。

## 5. 评估

先检查对齐模型的测试集指标。将权重路径中的 `alignment` 换成 `sft`，可比较监督模型和对齐模型。

| 检查什么 | 看哪些字段 | 怎么判断 |
|---|---|---|
| 列表能否使用 | `valid_sid`、`complete`、`duplicate_rate` | 前两项应为 1，重复率应为 0 |
| 选中了多少相关视频 | `recall`、`precision` | 分别以相关视频数和列表长度为分母 |
| 高反馈视频是否排在前面 | `ndcg` | 同一测试集上越高越好 |
| 推荐是否集中 | `coverage`、`diversity` | 分别看整个测试集覆盖的商品比例和单份列表内的差异 |

```bash
python3 -m onerec.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --items artifacts/onerec/shared/data/items.txt \
  --checkpoint artifacts/onerec/v2/alignment/best.pt
```

## 6. 推理

用第一条测试请求查看实际顺序。

```bash
python3 -m onerec.export \
  --checkpoint artifacts/onerec/v2/alignment/best.pt \
  --catalog artifacts/onerec/v2/alignment/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

## 7. 特征消融

保持网络和样本不变，对比输入特征。`history` 只看最近有效观看的商品序列，全部跳过时回退到最近曝光。`profile` 增加三组画像。上面的默认模型 `full` 使用画像、短期曝光和长期有效行为。

```bash
data=artifacts/onerec/shared/data
for mode in history profile; do
  out="artifacts/onerec/v2/sft_$mode"
  python3 -m onerec.v2.train --feature-mode "$mode" --num-layers 2 --experts 4 --top-k 2 \
    --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
    --catalog "$data/catalog.json" --sequences-file "$data/sequences.txt" --output-dir "$out"
  python3 -m onerec.evaluate --checkpoint "$out/best.pt" --catalog "$data/catalog.json" \
    --sequences-file "$data/sequences.txt" --test-file "$data/test.txt" --items "$data/items.txt"
done
```

与 `sft/best.pt` 的评估结果比较。输入窗口和编码方式也会随模式变化，单次结果无法分离各因素的贡献。

## 常用调整

- 准备数据时用 `--users`、`--sessions`、`--session-size` 调整用户数、每人请求数、列表长度，默认分别为 32、28、5。
- `--short-limit` 和 `--long-limit` 默认是 20 和 100。含画像的模式可加 `--user-id`，训练集外的用户映射为未知。
- `--kv-heads` 必须整除 `--nhead`。用 `--bias-step 0` 可以关闭专家偏置更新。
- 奖励验证与对齐的 `--dislike-rate` 默认为 0.3。比较首批曝光时保持种子、批大小、权重和模拟参数一致。
- `--epochs` 控制曝光轮数，`--updates` 控制每批更新次数。整批优势为零时跳过更新。

## 常见问题

**为什么没有奖励权重？** 奖励由历史观看时长分布计算。第 3 步只保存曝光记录和统计，第 4 步加载第 2 步的生成模型。

**为什么某一批没有更新？** 先看这一批的 `advantages`。所有视频的优势都为零时，GBPO 跳过该批。分位数大量并列或者历史桶为空时可能出现这种情况。

**输出目录非空怎么办？** 重跑时为该步骤指定新的输出目录，并同步更新后续命令中读取这些产物的路径。

**没有可用训练样本怎么办？** 先检查三段时间是否都有带历史、反馈已成熟的请求。若准备成功但监督训练没有合格样本，再检查训练行的 `reward` 分布与筛选阈值。

**权重和目录不匹配怎么办？** 推理时使用与 `best.pt` 同目录的 `catalog.json`。更换商品库或重新量化后，需要重新准备数据并训练下游模型。
