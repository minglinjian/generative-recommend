# MTGR 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](data/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有模型时，对[示例请求](../examples/mtgr/request.txt)打分。三个候选共用一份空历史，观察它们的预测结果有何不同。

```bash
python3 -m mtgr.export --checkpoint artifacts/mtgr/model/best.pt \
  --request examples/mtgr/request.txt
```

输出分数是点击、收藏、购买三个概率的平均值。示例使用默认种子生成的 32 件商品。更换商品库后，请使用新目录中的 ID 和属性重新构造请求。

## 最小完整示例

本模块自带日志模拟器，无需先训练 HSTU。只准备 DIN 或蒸馏数据时，完成第 1 步就可以返回对应指南。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 准备共享数据

```bash
python3 -m mtgr.data.synthetic --output-dir artifacts/mtgr/events --n-users 8 \
  --n-items 32 --days 60
python3 -m mtgr.data.prepare \
  --items artifacts/mtgr/events/items.txt \
  --requests artifacts/mtgr/events/requests.txt \
  --feedback artifacts/mtgr/events/feedback.txt \
  --meta-file artifacts/mtgr/events/meta.txt \
  --output-dir artifacts/mtgr/data
```

第一条命令生成 `events` 原始日志，第二条生成 `data` 训练目录。打开 `artifacts/mtgr/data/train.txt`，检查每件候选都有一行特征、标签和掩码。已有相同准备目录时直接复用。

### 2. 合并同一用户的请求，按各自曝光时点训练

假设同一用户在一个窗口内有 10 点和 11 点两次请求，10 点半发生一次点击。两次请求共享窗口开始前的历史和用户统计。[注意力掩码](masking.py)允许 11 点的候选读取这次点击，10 点的候选看不到它。各候选也不能读取其他候选。这样可以合并计算，同时保留每次曝光的时间边界。

模型在候选位置预测点击、收藏、购买，只用观察期已结束的标签计算损失。下面训练的是独立精排模型。若要继续[蒸馏](../distillation/guide.md#最小完整示例)，可以把这里的 `artifacts/mtgr/model/best.pt` 传给学生训练命令的 `--teacher-checkpoint`。

```bash
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --output-dir artifacts/mtgr/model --epochs 3 --d-model 16 --nhead 2 --num-layers 2
```

在 `model/summary.json` 查看最佳轮次和各任务有效标签数。验证集平均二分类交叉熵（BCE）最低的一轮保存在 `model/best.pt`。

### 3. 检查测试集和单次请求

```bash
python3 -m mtgr.evaluate --checkpoint artifacts/mtgr/model/best.pt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt
python3 -m mtgr.export --checkpoint artifacts/mtgr/model/best.pt \
  --request examples/mtgr/request.txt
```

第一条输出测试报告，第二条输出按三任务平均概率排序的商品。报告包含三目标 AUC/LogLoss、请求级 NDCG、有效标签数和训练发生率基线。无正负两类的 AUC、没有有效正收益请求的 NDCG 为 `null`，不伪造为零。指标只针对真实曝光候选集合，合成效果用于验证流程，不作为 MTGR 优于 HSTU 的证据。

## 调整历史和窗口

准备阶段固定三路数据、完整序列、标签、特征时点和聚合窗口。训练不生成数据、不重新切分；`--max-history` 只在加载时截取窗口开始前的静态历史。`--max-tokens` 限制整个用户窗口的 Token 数，超限明确报错；可以提高上限，或以较短的 `--window-seconds` 重新准备数据。改变 `--max-history` 或 `--max-tokens` 后需重新训练。改变 `--window-seconds` 后还要先重新准备数据。推理沿用权重中保存的配置。

## 使用自己的数据

| 手头的输入 | 从哪里开始 | 需要检查什么 |
|---|---|---|
| 四份原始日志 | 跳过模拟器，执行第 1 步的 `mtgr.data.prepare`，替换四个输入路径并指定新目录 | [商品属性与时间规则](data/schema.md#原始数据和切分)。更换准备目录后，训练和评估也要使用其中的切分与序列 |
| 已准备的 MTGR 数据 | 从第 2 步训练，或直接进入 [DIN](../din/guide.md) 和[蒸馏](../distillation/guide.md) | 同一份准备结果包含三个切分、`sequences.txt` 和 `meta.txt` |
| 已训练的权重和新请求 | 只运行第 3 步的 `mtgr.export`，替换 `--checkpoint` 和 `--request` | 按[单请求协议](data/schema.md#单请求推理)核对历史时间、窗口起点和每件候选的五列特征 |

独立评估需要与权重匹配的准备数据。推理从权重读取商品目录、类别词表、标准化统计和模型配置，不需要测试集。

## 运行模块测试

```bash
python3 -m pytest tests/test_mtgr.py -q
```

测试覆盖手算层计算、分组参数、精确掩码、多层未来/候选隔离、候选重排、padding/批次独立性、聚合/单请求一致性、时点统计、未成熟正例、训练集特征拟合、未知类别、Token 上限、指纹破坏、训练重载和评估/推理 CLI。
