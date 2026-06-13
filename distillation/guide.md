# 知识蒸馏实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../mtgr/data/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有全量产物时，打开 `artifacts/din/baseline/output/scores.json` 和 `artifacts/din/logit/output/scores.json`。按 `item_id` 找到同一件商品，比较预测概率和排序位置。也可以直接用学生模型推理。

```bash
python3 -m din.export --checkpoint artifacts/din/logit/best.pt \
  --request examples/mtgr/request.txt
```

## 最小完整示例

先完成 [MTGR 指南第 1 步](../mtgr/guide.md#1-准备共享数据)，确保 `artifacts/mtgr/data/meta.txt` 已生成。已有数据可直接复用。只想完成一次蒸馏，按第 1、2、4 步运行。若要判断蒸馏有没有帮助，再用同一份数据[训练独立 DIN 基线](../din/guide.md#1-训练独立基线)。

```mermaid
flowchart TD
    A["MTGR 准备数据"] --> B["训练 MTGR 教师"]
    A --> C["独立训练 DIN 基线（可选）"]
    A --> D["从头训练 DIN 学生"]
    B -->|冻结教师，提供蒸馏信号| D
    C --> E["在相同测试请求上比较"]
    D --> E
    D --> F["只加载学生权重推理"]
```

每次学生训练只选一种[蒸馏损失](losses.py)。三种方法对应四组独立实验，因为表示蒸馏有两种距离可选。

| 方法 | 学生向教师学习什么 | 学生权重目录（位于 `artifacts/din/`） |
|---|---|---|
| `logit` | 同一候选在三个任务上的软标签 | `logit/` |
| `feature` | 投影后候选表示的数值或方向 | `mse/`、`cosine/` |
| `relation` | 同一请求内各候选的相对得分分布 | `relation/` |

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 训练或复用 MTGR 教师

已有同一份准备数据训练的 MTGR 模型时，可跳过下方命令，把第 2、3 步的 `--teacher-checkpoint` 改为已有权重，例如 `artifacts/mtgr/model/best.pt`。

```bash
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --output-dir artifacts/mtgr/teacher --epochs 3
```

新训练的教师保存在 `artifacts/mtgr/teacher/best.pt`。学生训练会核对教师的商品索引和特征统计。

### 2. 冻结教师，用软标签训练新学生

每个批次里，教师和学生读取相同历史和候选。[训练程序](epoch.py)用成熟标签计算 BCE，用教师预测计算蒸馏损失。即使某个标签尚未成熟，该候选仍能获得教师的软标签。总损失为 `BCE + 蒸馏权重 × 蒸馏损失`，权重由 `--weight` 指定。教师始终冻结，表示蒸馏还会一起更新学生侧的投影层。

```bash
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt \
  --output-dir artifacts/din/logit --method logit --temperature 2 --epochs 3
```

打开 `artifacts/din/logit/history.jsonl`，比较 `batch_mean_losses` 下的 `bce`、`distillation` 和 `total`。默认权重为 1，前两项相加应接近第三项。选模只看真实成熟标签的 `validation.loss`，取最低的一轮。

### 3. 可选，比较表示与排序关系

```bash
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/mse \
  --method feature --feature-metric mse --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt \
  --output-dir artifacts/din/cosine --method feature --feature-metric cosine \
  --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt \
  --output-dir artifacts/din/relation --method relation --temperature 1 --epochs 3
```

前两条分别比较表示的数值与方向，第三条比较同请求候选的相对顺序。各实验独立训练，权重分别保存在 `mse`、`cosine`、`relation` 子目录中。

### 4. 用同一批数据评估学生

```bash
python3 -m din.evaluate --checkpoint artifacts/din/logit/best.pt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt
```

把 `logit` 换成 `baseline` 或已完成的其他方法。先对照各任务的有效标签数，再比较同一任务的 AUC、LogLoss 和请求级 NDCG。

## 如何保证对照可比

各组学生模型保持相同的 `--d-model`、随机种子和训练预算。蒸馏自动沿用教师的历史长度和 Token 上限，基线也要使用相同配置。温度和 `--weight` 仅使用验证集选择，不根据测试结果调参。

`history.jsonl` 记录 batch 均值损失、跳过数及验证指标；按验证成熟标签 BCE 选择 `best.pt`，最后重载一次测试。`summary.json` 包含三目标 AUC/LogLoss、请求级 NDCG、参数量和单请求前向耗时。耗时采用测试集第一个请求，同一 CPU 线程设置，预热 3 次后重复 20 次；只作小规模工程对照，不代表工业吞吐。合成数据仅验证正确性，不保证蒸馏提升。

## 常见问题

教师权重与数据不匹配时，请核对商品索引、特征统计和训练参数。单候选请求没有可比较的顺序，因此跳过关系损失。若有成熟标签，该请求仍参与 BCE 训练。

```bash
python3 -m pytest tests/test_distillation.py tests/test_mtgr.py -q
```
