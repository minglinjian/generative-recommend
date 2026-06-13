# TIGER 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](data/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有全量产物时，运行下面的命令。把 `0 1 2` 换成目录里的其他 ID，对比返回的商品和分数。分数越大，模型越倾向于该路径。

```bash
python3 -m tiger.export --checkpoint artifacts/tiger/model/best.pt \
  --catalog artifacts/tiger/model/catalog.json --history 0 1 2 --top-k 5 \
  --beam-width 10
```

## 最小完整示例

先按 [RQ-VAE 最小示例](../rqvae/guide.md#最小完整示例) 生成 `artifacts/rqvae/output/catalog.json` 和 `artifacts/rqvae/data/items.txt`，再执行下面的步骤。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

量化阶段已经确定每件商品的 SID。TIGER 学习的是**给定历史，下一件商品的 SID 是什么**。下面三步分别构造预测目标、训练逐位预测模型、把生成路径还原成商品。

### 1. 用商品向量模拟消费序列

```bash
python3 -m tiger.data.prepare --catalog artifacts/rqvae/output/catalog.json \
  --items artifacts/rqvae/data/items.txt --output-dir artifacts/tiger/data \
  --n-users 8 --min-length 5 --max-length 7
```

在 `data/sequences.txt` 选一个用户。假设他依次消费 A、B、C、D、E，训练样本为 A → B 和 A、B → C，验证目标为 D，测试目标为 E。对照 `data/test.txt`，确认预测 E 时历史截止到 D。

### 2. 根据历史逐位预测目标 SID

[训练时](epoch.py)，编码器读取历史商品对应的 SID。解码器用真实目标的前缀预测下一个符号，逐位计算交叉熵。验证时模型需要自己生成整条路径，选模依据是还原出的目标商品排在第几位。

```bash
python3 -m tiger.train \
  --train-file artifacts/tiger/data/train.txt \
  --validation-file artifacts/tiger/data/validation.txt \
  --test-file artifacts/tiger/data/test.txt \
  --sequences-file artifacts/tiger/data/sequences.txt \
  --catalog artifacts/tiger/data/catalog.json \
  --output-dir artifacts/tiger/model --max-history 20 --epochs 2 --d-model 16 \
  --nhead 2 --num-layers 1 --dim-feedforward 32 --beam-width 10
```

检查 `model/summary.json`。按验证 NDCG@10 选模，推理时使用同目录的 `best.pt` 和 `catalog.json`。

### 3. 生成候选并评估

[推理时](generation.py)没有真实前缀。束搜索每步只延伸目录允许的路径，保留得分靠前的分支。每条完整路径对应一件商品，因此 `--top-k 5` 给出下一件商品的五个备选。训练结束时已重载最佳权重测试，下面的独立评估可复查结果。

```bash
mkdir -p artifacts/tiger/output
python3 -m tiger.export --checkpoint artifacts/tiger/model/best.pt \
  --catalog artifacts/tiger/model/catalog.json --history 0 1 2 --top-k 5 \
  --beam-width 10 \
  > artifacts/tiger/output/recommendations.json
python3 -m tiger.evaluate --checkpoint artifacts/tiger/model/best.pt \
  --catalog artifacts/tiger/model/catalog.json \
  --test-file artifacts/tiger/data/test.txt \
  --sequences-file artifacts/tiger/data/sequences.txt \
  > artifacts/tiger/output/evaluation.json
```

独立评估默认计算测试集指标，使用 `--split validation` 可改为验证集。只需指定所选切分的路径，省略时从 `--sequences-file` 所在目录按原文件名读取。

第一份报告对应指定历史，第二份基于测试集。重定向会覆盖同名报告。

## 检查结果

- `artifacts/tiger/data/`：完整 `sequences.txt`、三路目标引用与数据清单。
- `artifacts/tiger/model/`：`best.pt`、配套 `catalog.json`、逐轮记录与 `summary.json`。
- `artifacts/tiger/output/recommendations.json`：候选商品及生成分数。
- `artifacts/tiger/output/evaluation.json`：留出数据的 Recall、NDCG 等指标与基线。

Recall 衡量是否找回目标商品，NDCG 同时考虑目标排位；覆盖率与合法率用于检查输出范围。确认推荐 ID 属于目录且报告正常生成。`--history 0 1 2` 只适用于示例商品目录，换自己的目录后需换成已知商品 ID。

## 导入已有交互

第 1 步默认用商品向量模拟消费序列。已有交互时，按[原始序列格式](data/schema.md#输入和校验)准备交互文件。第 1 步保留 `--catalog` 和 `--output-dir`，去掉 `--items` 和模拟参数，用 `--sequences` 指定交互文件的实际路径。后续训练仍读取准备后的 TXT 文件。

`--sequences` 与 `--items` 互斥；导入已有序列时不能指定 `--n-users`、`--min-length`、`--max-length`、`--seed`。模拟模式省略这些参数时采用默认值，清单仅在模拟模式记录实际使用的生成参数。

## 数据与参数

用[同一用户的四个预测目标](data/schema.md#从一条序列还原三种样本)核对切分。热门基线只统计训练前缀。`--max-history` 默认 20，按商品数计。改变历史长度无需重新准备数据，但需要训练新模型，评估与推理沿用权重中的配置。

`--d-model`、`--nhead`、`--num-layers` 控制模型规模；`--beam-width` 是生成时保留的搜索分支数。完整参数见 `python3 -m tiger.train --help`。可使用 [RQ-KMeans](../rqkmeans/README.md) 的 Catalog 和商品文件替换量化来源；更换来源后重新准备、训练，不能混用已有模型与新目录。
