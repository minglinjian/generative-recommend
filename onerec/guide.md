# OneRec 共享数据与跨版本对照

[模块首页](README.md) · [V1 完整指南](v1/guide.md) · [V2 完整指南](v2/guide.md) · [数据协议](data/schema.md)

只跑一个版本时，直接打开对应指南即可。比较两版时，先准备一次数据，再分别训练，最后在同一批测试请求上比较。

## 从哪里读训练代码

先看 [training/supervised.py](training/supervised.py) 的 `train()`。每批数据包含用户特征 `source`、右移后的解码输入 `inputs` 和监督目标 `targets`。训练循环先计算有效 SID 码位的交叉熵，再加入专家负载均衡损失，反向传播、裁剪梯度并更新参数。每轮结束后，按验证集交叉熵保存最优模型。

- 查看单条样本，读 [dataset.py](data/dataset.py) 的 `build_sample()`。[准备程序](data/prepare.py) 调用它生成每条会话样本。先用 `history_end` 截断历史，再计算画像、长短期行为和已观看商品，最后合入目标列表和奖励。在训练循环前查看 `rows[0]['context']['profile']` 即可看到首条样本的画像。
- DataLoader 通过 `collate_fn` 调用 [features/batching.py](features/batching.py) 的 `batch()`。[collate_user_features()](data/dataset.py) 按画像字段顺序生成 `source.profile`，每行对应一条请求。
- 查看模型如何预测目标码位，读 [modules/base.py](modules/base.py) 的 `log_probability()`。
- 查看权重保存和加载时核对的配置，读 [training/checkpoint.py](training/checkpoint.py)。

## 完整实验

在项目根目录执行，默认使用 CPU。已有 Python 3.9 以上版本及项目依赖时跳过安装。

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

打开 `shared/data/sessions.txt` 看第一行。默认每次请求展示 5 个视频，每个视频都有观看时长和点赞记录。再看 `shared/data/meta.txt` 的 `counts`，训练、验证、测试三份样本都应非空。后续步骤共用这份数据。想知道一行样本如何对应用户历史和目标列表，可以跟着[测试集第一条样本](data/schema.md#还原一次测试请求)看。

`--max-history` 只限制商品 ID 历史长度。短期窗口保留最近 `--short-limit` 条曝光，长期窗口从更早的记录中选取最近 `--long-limit` 条有效行为。活跃度按请求前全部已成熟的观看记录计算。

准备时用 `--min-reward`（默认 0.4）筛选监督样本。`train.txt` 保存编码后的特征、解码输入和标签，`reward_train.txt` 保留训练期内有历史且反馈在训练截止前或截止时成熟的曝光特征和奖励，不受奖励阈值限制，`requests_train.txt` 供偏好采样，`tiger_train.txt` 供单商品对照。训练从样本目录的 `config.txt` 读取模型维度，按 `validation.txt` 选模。`test.txt` 留给独立评估。

## 分别训练

- [V1](v1/guide.md#v1-监督训练与-ipa) 依次训练 Dense、MoE、奖励模型和 IPA 对齐模型。
- [V2](v2/guide.md#2-监督训练) 训练监督模型，检查模拟奖励，再执行 GBPO 对齐。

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

打开 `artifacts/onerec/output/comparison.json`，按下面的顺序读。

| 检查什么 | 看哪些字段 | 怎么判断 |
|---|---|---|
| 列表能否使用 | `valid_sid`、`complete`、`duplicate_rate` | 前两项应为 1，重复率应为 0 |
| 选中了多少相关视频 | `recall`、`precision` | 分别以相关视频数和列表长度为分母 |
| 高反馈视频是否排在前面 | `ndcg` | 同一测试集上越高越好。重复商品仅首次计分，后续商品的排名保持不变 |
| 推荐是否集中 | `coverage`、`diversity` | 分别看整个测试集覆盖的商品比例和单份列表内的差异 |

默认测试集只有 32 次请求。先比较 `dense` 和 `moe`，再比较 `moe` 和 `alignment`，把专家网络与偏好学习的影响分开看。

比较 `v2` 和 `gbpo` 可以观察模拟曝光对齐前后的变化。使用全量脚本时，同一份报告还包含两版的特征消融结果。

## 接入自己的会话

V2 的 GBPO 对齐依赖内置模拟器，无法直接使用自有日志。

按[原始会话格式和切分规则](data/schema.md#原始会话与切分规则)准备日志和配套的商品向量、目录。在第 1 步的会话准备命令中，用 `--source` 指定日志路径，`--session-size` 指定每行展示的视频数，`--cutoffs` 依次传入训练、验证和测试的结束时间。

准备完成后检查 `meta.txt` 的 `counts`。每个切分都要有带历史且反馈已成熟的请求。若列表长度大于 5，多模型对照实验还需把 `--beam-width` 提高到至少等于列表长度。

## 常见问题

**输出目录非空怎么办？** 重跑时为该步骤指定新的输出目录，并同步更新后续命令中读取这些产物的路径。

**没有可用训练样本怎么办？** 先检查三段时间是否都有带历史、反馈已成熟的请求。若准备时报“没有达到奖励阈值的训练会话”，可将 `--min-reward` 设为 0，在新目录重新准备。查看新目录中 `reward_train.txt` 的 `reward` 分布，再选择合适的阈值重新准备，并同步更新后续命令的输入路径。

**权重和目录不匹配怎么办？** 推理时使用准备目录中的 `catalog.json`。更换商品库或重新量化后，需要重新准备数据并训练下游模型。
