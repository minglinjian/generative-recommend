# OneRec V1 实验指南

[版本介绍](README.md) · [算法原理](theory.md) · [奖励说明](reward/README.md) · [数据协议](../data/schema.md)

已有全量产物时可直接推理。第一次运行请从[完整实验](#完整实验)开始。所有命令都在项目根目录执行。

## 快速体验

```bash
# V1 经过 IPA 对齐
python3 -m onerec.eval.export \
  --checkpoint artifacts/onerec/v1/alignment/best.pt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

先看输出中 `recommendations` 的第一项。`items` 给出从左到右的展示顺序，`score` 越大，模型越倾向于生成这份列表。每一项都是一份完整方案，展示时取第一份即可。

推理统一使用 `--request` 提供请求。`--filter-history` 可排除已观看商品。

## 完整实验

### 1. 准备会话数据

先按[共享指南](../guide.md#完整实验)安装依赖、生成商品目录和会话。已有配套的 `artifacts/onerec/shared/data/` 可直接从第 2 步开始。两版共用这份数据。

## V1 监督训练与 IPA

以下目录均相对于 `artifacts/onerec/v1/`。**生成模型**根据观看历史生成一整屏视频，**奖励模型（RM）**根据观看历史和一份候选列表预测用户反馈。两个模型都训练好后，才开始偏好对齐。

```mermaid
flowchart TD
    A["训练会话"] --> B["筛选高奖励会话"]
    B --> C["监督训练生成模型（SFT）"]
    A --> D["用全部训练会话训练奖励模型（RM）"]
    C --> E["用 MoE 权重初始化当前生成模型"]
    D --> G["冻结奖励模型"]
    subgraph IPA["迭代偏好对齐（IPA）"]
        F["复制并冻结本轮参考模型"] --> H["当前生成模型生成多份候选列表"] --> I["奖励模型打分，构造偏好对"]
        I --> J["NTP 与 DPO 联合更新生成模型"]
        J -->|下一轮同步最新权重| F
    end
    E --> F
    B -->|真实曝光列表| J
    G --> I
    F --> J
    J --> K["按验证集表现保存最佳生成模型"]
```

**IPA 每轮刷新参考模型和偏好对。生成模型同时学习真实曝光顺序（NTP）和候选列表间的偏好（DPO）。** 第 4 步的一条命令会执行整个循环。

### 2. 监督训练生成模型（SFT）

生成模型学习在给定观看历史时复现高反馈列表。默认只选取 `reward >= 0.4` 的训练会话，用实际展示的视频顺序作为生成目标。下面的 Dense 和 MoE 从头独立训练，使用相同的样本和目标。只跑偏好对齐主流程时可以跳过 2.1，跨版本对照需要两份模型。

#### 2.1 训练 Dense 对照模型，生成第一份列表

先用普通前馈网络（Dense）跑通从观看历史到推荐结果的流程。训练完成后，第二条命令会读取刚保存的权重。

```bash
python3 -m onerec.v1.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --output-dir artifacts/onerec/v1/dense

python3 -m onerec.eval.export \
  --checkpoint artifacts/onerec/v1/dense/best.pt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

检查第一份列表是否有 5 个不同的 ID。只想体验列表生成时，到这里就可以停下。想看训练过程，可以打开 `dense/history.jsonl` 对比各轮的 `validation.token_ce`，数值最低的一轮保存在 `best.pt`。

#### 2.2 训练用于后续对齐的稀疏专家模型（MoE）

下面的命令配置 4 个专家，每个位置调用其中 2 个。训练完成后，第 4 步会读取验证集 `token_ce` 最低的 `moe/best.pt`。

```bash
python3 -m onerec.v1.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --output-dir artifacts/onerec/v1/moe \
  --experts 4 --top-k 2
```

打开 `moe/history.jsonl`，查看 `training.usage`。每层有 4 个分派比例，总和应接近 1。若某个专家连续多轮接近 0，说明它很少参与计算。

### 3. 训练奖励模型（RM），检查预测误差

[奖励模型](reward/README.md)使用 [`reward_train.txt`](../data/schema.md#traintxtvalidationtxttesttxt) 学习高、低反馈列表的差异，无需加载生成模型权重。

第二条命令在测试集上比较预测奖励和实际记录的奖励。

```bash
python3 -m onerec.v1.reward.train \
  --train-file artifacts/onerec/shared/data/reward_train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --output-dir artifacts/onerec/v1/reward

python3 -m onerec.v1.reward.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v1/reward/best.pt
```

终端会输出平均绝对误差 `mae` 和均方误差 `mse`。例如 `mae` 为 0.08，表示在 0 到 1 的奖励尺度上，预测值与记录值平均相差 0.08。

### 4. 用 NTP 和 DPO 迭代优化生成模型（IPA）

#### 4.1 初始化三个模型

[对齐程序](alignment/train.py) 读取两份权重。只有当前生成模型参与参数更新。

| 模型 | 初始权重 | 每轮的职责 |
|---|---|---|
| 当前生成模型 | `moe/best.pt` | 生成候选列表，接受联合损失更新 |
| 参考模型 | 首轮复制 MoE 权重 | 每轮开始时复制当前生成模型，轮内冻结，提供两份候选列表的参考概率 |
| 固定奖励模型 | `reward/best.pt` | 预测每份候选列表的奖励，决定偏好顺序 |

#### 4.2 每轮怎样构造偏好对并更新模型

1. **生成候选。** 对每条训练请求，当前生成模型根据同一段观看历史，用束搜索生成多份完整列表。
2. **构造偏好对。** 奖励模型给这些列表打分，取最高分列表为 `chosen`，最低分列表为 `rejected`。只有分差严格大于 `--min-margin`（默认 0）才保留这对列表。这里的分数是模型预测值，候选列表没有新的真实用户反馈。
3. **计算 DPO。** 当前生成模型和参考模型分别计算两份列表的对数概率差（`chosen` 减 `rejected`）。[DPO 损失](../training/losses.py) 鼓励当前模型把这个差值提高到参考模型之上，让它更倾向于生成优选列表。
4. **联合更新。** 从达到 `--min-reward` 的训练会话中独立取一批真实曝光列表，按 SFT 的方式计算下一码位预测损失（NTP）。每步用 `loss = ntp_loss + dpo_weight × dpo_loss` 更新一次生成模型。
5. **进入下一轮 IPA。** 将本轮最后一次更新后的权重复制给参考模型，再重新生成候选并配对。即使最佳验证权重来自更早的轮次，下一轮也从最新权重继续。

#### 4.3 运行两轮并检查结果

`--rounds` 控制刷新参考模型和偏好对的轮数，`--epochs` 控制每轮训练几个 epoch。每个 epoch 遍历完批次较多的一组数据，另一组用完后重新洗牌取样。下面显式写出默认值。

```bash
python3 -m onerec.v1.alignment.train \
  --exposures-file artifacts/onerec/shared/data/requests_train.txt \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v1/moe/best.pt \
  --reward artifacts/onerec/v1/reward/best.pt \
  --rounds 2 --epochs 1 --dpo-weight 1.0 \
  --output-dir artifacts/onerec/v1/alignment
```

在 `artifacts/onerec/v1/alignment/` 下检查三类产物。

- **偏好对**　从 `pairs_1.txt` 和 `pairs_2.txt` 找一个两轮都有的 `session_id`，比较 `chosen` 和 `rejected` 是否变化。每行都应满足 `chosen_reward > rejected_reward`。
- **训练记录**　查看 `history.jsonl`。默认有两条记录，`iteration` 分别为 1 和 2，`epoch` 都为 1。`pairs` 是本轮偏好对数量。`ntp_loss`、`dpo_loss` 和 `loss` 分别记录每个 epoch 内两项损失及联合损失的逐步平均值。
- **最佳权重**　不同轮次的偏好对难度可能不同，程序用同一批验证会话的 `validation.token_ce` 跨轮选出最低值对应的 `best.pt`。最终保存的模型可能来自较早的轮次。

详见[偏好对构建](alignment/preferences.py)、[参数更新](alignment/epoch.py)和[偏好学习原理](theory.md#偏好学习)。

## 5. 评估

先检查对齐模型的测试集指标。将权重路径中的 `alignment` 换成 `moe`，可比较监督模型和对齐模型。

指标含义和检查顺序见[列表评估指标](../guide.md#评估指标)。

```bash
python3 -m onerec.eval.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --items artifacts/onerec/shared/data/items.txt \
  --checkpoint artifacts/onerec/v1/alignment/best.pt
```

## 6. 推理

按[快速体验](#快速体验)加载对齐权重，用第一条测试请求核对展示顺序。

## 常用调整

- 监督训练和 IPA 共用准备阶段按 `--min-reward` 筛选的 `train.txt`。
- `--rounds` 控制 IPA 轮数，`--beta` 控制偏好强度，默认分别为 2 和 0.1。
- `--dpo-weight` 是联合损失中 DPO 的权重，默认 1.0，须为有限正数。偏好训练的 `--beam-width` 至少为 2。

## 常见问题

输出目录非空、训练样本不足或权重与目录不匹配时，见[共享排查步骤](../guide.md#常见问题)。
