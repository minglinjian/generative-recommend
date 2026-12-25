# OneRec 共享数据与跨版本对照

[模块首页](README.md) · [V1 完整指南](v1/guide.md) · [V2 完整指南](v2/guide.md) · [数据协议](data/schema.md)

首次运行请从[准备会话数据](#完整实验)开始。已有共享数据可直接[选择训练版本](#分别训练)，已有所有模型可运行[多模型对照](#多模型对照)。

## 从哪里读训练代码

1. [准备程序](data/prepare.py)调用 [build_sample()](data/dataset.py)，按 `history_end` 截断历史并构造画像、行为、目标列表和奖励。
2. [training_batch()](features/batching.py)补齐长短期行为，返回用户特征、右移输入和目标。[UserEncoder](features/context.py)拼接三路表示。
3. [监督训练](training/supervised.py)计算[有效码位的交叉熵](training/losses.py)。V1 可加入专家均衡损失，V2 在参数更新后调整路由偏置。两版都按[验证集交叉熵](training/metrics.py)选模。
4. [权重加载](training/checkpoint.py)按架构恢复模型。[模型基类](modules/base.py)的 `log_probability()` 计算整份列表的对数概率。

## 完整实验

先完成[环境准备](../README.md#环境准备)，以下命令都在项目根目录执行。

### 1. 准备会话数据

V1 和 V2 只需准备一次数据。如果 `artifacts/onerec/shared/data/` 已有配套模拟会话，跳过整个第 1 步。

**准备商品目录。** 按 [RQ-KMeans 指南第 1 至 3 步](../rqkmeans/guide.md#最小完整示例)生成 `artifacts/rqkmeans/data/items.txt` 和 `artifacts/rqkmeans/output/catalog.json`。已有配套文件可直接复用。使用 [RQ-VAE](../rqvae/guide.md#最小完整示例) 时，同时替换下面的两个输入路径。

**生成模拟会话。** 同一批商品只需运行一次。

```bash
python3 -m onerec.data.prepare \
  --catalog artifacts/rqkmeans/output/catalog.json \
  --items artifacts/rqkmeans/data/items.txt \
  --output-dir artifacts/onerec/shared/data
```

打开 `artifacts/onerec/shared/data/sessions.txt` 看第一行。默认每次请求展示 5 个视频，每个视频都有观看时长和点赞记录。再看 `artifacts/onerec/shared/data/meta.txt` 的 `counts`，训练、验证、测试三份样本都应非空。后续步骤共用这份数据。想知道一行样本如何对应用户历史和目标列表，可以跟着[测试集第一条样本](data/schema.md#还原一次测试请求)看。

`--max-history` 只限制商品 ID 历史长度。短期窗口保留最近 `--short-limit` 条曝光，长期窗口从更早的记录中选取最近 `--long-limit` 条有效行为。活跃度按请求前全部已成熟的观看记录计算。

准备时用 `--min-reward`（默认 0.4）筛选监督训练和单商品对照样本。奖励训练与偏好采样保留低奖励会话，详见[样本与切分协议](data/schema.md#traintxtvalidationtxttesttxt)。

- 准备数据时用 `--users`、`--sessions`、`--session-size` 调整用户数、每人请求数、列表长度，默认分别为 32、28、5。
- `--short-limit` 和 `--long-limit` 默认是 20 和 100。训练时可加 `--user-id`，训练集外的用户映射为未知。

## 分别训练

- [V1](v1/guide.md#v1-监督训练与-ipa) 依次训练 Dense、MoE、奖励模型和 IPA 对齐模型。
- [V2](v2/guide.md#2-监督训练) 训练监督模型，再用同一批曝光执行 GBPO 对齐。

## 多模型对照

以下命令读取V1 和 V2 的五份生成模型权重，用相同会话训练 TIGER 基线。每份列表拆成多条「同一段历史 → 一件目标商品」样本。仅比较第一代时可去掉 `--v2` 和 `--gbpo` 两行。示例中两版网络层数不同，指标差异也受层数影响。

```bash
python3 -m onerec.eval.benchmark \
  --train-file artifacts/onerec/shared/data/tiger_train.txt \
  --validation-file artifacts/onerec/shared/data/validation.txt \
  --test-file artifacts/onerec/shared/data/test.txt \
  --catalog artifacts/onerec/shared/data/catalog.json \
  --items artifacts/onerec/shared/data/items.txt \
  --dense artifacts/onerec/v1/dense/best.pt \
  --moe artifacts/onerec/v1/moe/best.pt \
  --alignment artifacts/onerec/v1/alignment/best.pt \
  --v2 artifacts/onerec/v2/sft/best.pt \
  --gbpo artifacts/onerec/v2/alignment/best.pt \
  --output-dir artifacts/onerec/output
```

## 评估指标

单模型评估和 `artifacts/onerec/output/comparison.json` 使用相同的列表指标。

| 检查什么 | 看哪些字段 | 怎么判断 |
|---|---|---|
| 列表能否使用 | `valid_sid`、`complete`、`duplicate_rate` | 前两项应为 1，重复率应为 0 |
| 选中了多少相关视频 | `recall`、`precision` | 分别以相关视频数和列表长度为分母 |
| 高反馈视频是否排在前面 | `ndcg` | 同一测试集上越高越好。重复商品仅首次计分，后续商品的排名保持不变 |
| 推荐是否集中 | `coverage`、`diversity` | 分别看整个测试集覆盖的商品比例和单份列表内的差异 |

默认测试集只有 32 次请求。先比较 `dense` 和 `moe`，再比较 `moe` 和 `alignment`，把专家网络与偏好学习的影响分开看。

比较 `v2` 和 `gbpo` 可以观察历史曝光对齐前后的变化。

## 接入自己的会话

要同时准备 V2 的 GBPO 输入，请为每条有效训练会话提供历史策略的目录指纹 `catalog`、逐码位概率 `old` 和点踩标记 `dislikes`，详见[逐视频曝光日志](data/schema.md#v2-历史曝光日志)。

按[原始会话格式和切分规则](data/schema.md#原始会话与切分规则)准备日志和配套的商品向量、目录。在第 1 步的会话准备命令中，用 `--source` 指定日志路径，`--session-size` 指定每行展示的视频数，`--cutoffs` 依次传入训练、验证和测试的结束时间。

准备完成后检查 `meta.txt` 的 `counts`。每个切分都要有带历史且反馈已成熟的请求。若列表长度大于 5，多模型对照实验还需把 `--beam-width` 提高到至少等于列表长度。

## 常见问题

**输出目录非空怎么办？** 重跑时为该步骤指定新的输出目录，并同步更新后续命令中读取这些产物的路径。

**没有可用训练样本怎么办？** 先检查三段时间是否都有带历史、反馈已成熟的请求。若准备时报“没有达到奖励阈值的训练会话”，可将 `--min-reward` 设为 0，在新目录重新准备。查看新目录中 `reward_train.txt` 的 `reward` 分布，再选择合适的阈值重新准备，并同步更新后续命令的输入路径。

**权重和目录不匹配怎么办？** 推理时使用准备目录中的 `catalog.json`。更换商品库或重新量化后，需要重新准备数据并训练下游模型。
