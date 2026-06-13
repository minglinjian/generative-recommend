# OneRec V1 实验指南

[版本介绍](README.md) · [算法原理](theory.md) · [奖励说明](reward/README.md) · [数据协议](../data/schema.md)

已有全量产物时可直接推理。第一次运行请从[完整实验](#完整实验)开始。所有命令都在项目根目录执行。

## 快速体验

```bash
# V1 经过 IPA 对齐
python3 -m onerec.export \
  --checkpoint artifacts/onerec/v1/alignment/best.pt \
  --catalog artifacts/onerec/v1/alignment/catalog.json \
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
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --output-dir artifacts/onerec/v1/dense

python3 -m onerec.export \
  --checkpoint artifacts/onerec/v1/dense/best.pt \
  --catalog artifacts/onerec/v1/dense/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

检查第一份列表是否有 5 个不同的 ID。只想体验列表生成时，到这里就可以停下。想看训练过程，可以打开 `dense/history.jsonl` 对比各轮的 `validation.token_ce`，数值最低的一轮保存在 `best.pt`。

#### 2.2 训练用于后续对齐的稀疏专家模型（MoE）

下面的命令配置 4 个专家，每个位置调用其中 2 个。训练完成后，第 4 步会读取验证集 `token_ce` 最低的 `moe/best.pt`。

```bash
python3 -m onerec.v1.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --output-dir artifacts/onerec/v1/moe \
  --experts 4 --top-k 2
```

打开 `moe/history.jsonl`，查看 `training.usage`。每层有 4 个分派比例，总和应接近 1。若某个专家连续多轮接近 0，说明它很少参与计算。

### 3. 训练奖励模型（RM），检查预测误差

奖励模型需要学会区分高、低反馈列表，因此保留全部训练曝光，包括第 2 步筛掉的低奖励会话。它根据观看历史和实际展示的列表预测 `reward`，用均方误差训练，将验证集平均绝对误差最低的模型保存为 `reward/best.pt`。这一步不依赖生成模型权重。

第二条命令在测试集上比较预测奖励和实际记录的奖励。

```bash
python3 -m onerec.v1.reward.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --output-dir artifacts/onerec/v1/reward

python3 -m onerec.v1.reward.evaluate \
  --test-file artifacts/onerec/shared/data/test.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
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
3. **计算 DPO。** 当前生成模型和参考模型分别计算两份列表的对数概率差（`chosen` 减 `rejected`）。[DPO 损失](alignment/losses.py) 鼓励当前模型把这个差值提高到参考模型之上，让它更倾向于生成优选列表。
4. **联合更新。** 从达到 `--min-reward` 的训练会话中独立取一批真实曝光列表，按 SFT 的方式计算下一码位预测损失（NTP）。每步用 `loss = ntp_loss + dpo_weight × dpo_loss` 更新一次生成模型。
5. **进入下一轮 IPA。** 将本轮最后一次更新后的权重复制给参考模型，再重新生成候选并配对。即使最佳验证权重来自更早的轮次，下一轮也从最新权重继续。

#### 4.3 运行两轮并检查结果

`--rounds` 控制刷新参考模型和偏好对的轮数，`--epochs` 控制每轮训练几个 epoch。每个 epoch 遍历完批次较多的一组数据，另一组用完后重新洗牌取样。下面显式写出默认值。

```bash
python3 -m onerec.v1.alignment.train \
  --train-file artifacts/onerec/shared/data/train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --sequences-file artifacts/onerec/shared/data/sequences.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --checkpoint artifacts/onerec/v1/moe/best.pt \
  --reward artifacts/onerec/v1/reward/best.pt \
  --rounds 2 --epochs 1 --dpo-weight 1.0 --min-reward 0.4 \
  --output-dir artifacts/onerec/v1/alignment
```

在 `artifacts/onerec/v1/alignment/` 下检查三类产物。

- **偏好对**　从 `pairs_1.txt` 和 `pairs_2.txt` 找一个两轮都有的 `session_id`，比较 `chosen` 和 `rejected` 是否变化。每行都应满足 `chosen_reward > rejected_reward`。
- **训练记录**　查看 `history.jsonl`。默认有两条记录，`iteration` 分别为 1 和 2，`epoch` 都为 1。`pairs` 是本轮偏好对数量。`ntp_loss`、`dpo_loss` 和 `loss` 分别记录每个 epoch 内两项损失及联合损失的逐步平均值。
- **最佳权重**　不同轮次的偏好对难度可能不同，程序用同一批验证会话的 `validation.token_ce` 跨轮选出最低值对应的 `best.pt`。最终保存的模型可能来自较早的轮次。

详见[偏好对构建](alignment/preferences.py)、[参数更新](alignment/epoch.py)和[偏好学习原理](theory.md#偏好学习)。

## 5. 评估

先检查对齐模型的测试集指标。将权重路径中的 `alignment` 换成 `moe`，可比较监督模型和对齐模型。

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
  --checkpoint artifacts/onerec/v1/alignment/best.pt
```

## 6. 推理

用第一条测试请求查看实际顺序。

```bash
python3 -m onerec.export \
  --checkpoint artifacts/onerec/v1/alignment/best.pt \
  --catalog artifacts/onerec/v1/alignment/catalog.json \
  --request artifacts/onerec/shared/data/request.txt
```

## 7. 特征消融

保持网络和样本不变，对比输入特征。`history` 只看最近有效观看的商品序列，全部跳过时回退到最近曝光。`profile` 增加三组画像。上面的默认模型 `full` 使用画像、短期曝光和长期有效行为。

```bash
data=artifacts/onerec/shared/data
for mode in history profile; do
  out="artifacts/onerec/v1/moe_$mode"
  python3 -m onerec.v1.train --feature-mode "$mode" --num-layers 1 --experts 4 --top-k 2 \
    --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
    --catalog "$data/catalog.json" --sequences-file "$data/sequences.txt" --output-dir "$out"
  python3 -m onerec.evaluate --checkpoint "$out/best.pt" --catalog "$data/catalog.json" \
    --sequences-file "$data/sequences.txt" --test-file "$data/test.txt" --items "$data/items.txt"
done
```

与 `moe/best.pt` 的评估结果比较。输入窗口和编码方式也会随模式变化，单次结果无法分离各因素的贡献。

## 常用调整

- 准备数据时用 `--users`、`--sessions`、`--session-size` 调整用户数、每人请求数、列表长度，默认分别为 32、28、5。
- `--short-limit` 和 `--long-limit` 默认是 20 和 100。含画像的模式可加 `--user-id`，训练集外的用户映射为未知。
- 监督训练和 IPA 使用相同的 `--min-reward`，默认 0.4。
- `--rounds` 控制 IPA 轮数，`--beta` 控制偏好强度，默认分别为 2 和 0.1。
- `--dpo-weight` 是联合损失中 DPO 的权重，默认 1.0，须为有限正数。偏好训练的 `--beam-width` 至少为 2。

## 常见问题

**输出目录非空怎么办？** 重跑时为该步骤指定新的输出目录，并同步更新后续命令中读取这些产物的路径。

**没有可用训练样本怎么办？** 先检查三段时间是否都有带历史、反馈已成熟的请求。若准备成功但监督训练没有合格样本，再检查训练行的 `reward` 分布与筛选阈值。

**权重和目录不匹配怎么办？** 推理时使用与 `best.pt` 同目录的 `catalog.json`。更换商品库或重新量化后，需要重新准备数据并训练下游模型。
