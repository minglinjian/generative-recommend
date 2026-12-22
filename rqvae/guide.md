# RQ-VAE 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../common/items/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

打开 `artifacts/rqvae/output/semantic_ids.csv`，选两行比较各级码字。再打开同目录的 `metrics.json`，对照 `num_items` 和 `unique_sids`。如果后者更小，说明不同商品共享了原始编码。下游请用带消歧规则的 `catalog.json`。

## 最小完整示例

本实验学习给商品编码，输入是 320 件模拟商品的向量，无需用户行为数据。先在训练集上学习一套码本，再用同一套码本给全量商品编码。下游生成模型读取导出的目录，无需加载 RQ-VAE 权重。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 准备商品向量

```bash
python3 -m rqvae.data.prepare --output-dir artifacts/rqvae/data --n-items 320
```

在 `data/items.txt` 中查看一条商品记录。训练、验证、测试按商品拆开，全量文件留给最后的导出步骤。

### 2. 初始化码本并联合训练编码器、码本和解码器

下面一条命令完成两个阶段。

1. **初始化。** 准备阶段已经用训练集拟合标准化参数。将编码器输出逐层做 K-Means，每层减去选中的中心，把剩余部分交给下一层。这里的 K-Means 在本模块内部运行，无需先训练 RQ-KMeans。
2. **联合训练。** [模型](model.py)把各层选中的码字相加，交给解码器重建商品向量。重建损失衡量信息保留程度，码本损失让码字接近对应残差，承诺损失约束编码器输出。每件商品逐层选中的码字编号组成原始 SID。

```bash
python3 -m rqvae.train \
  --train-file artifacts/rqvae/data/train.txt \
  --validation-file artifacts/rqvae/data/validation.txt \
  --output-dir artifacts/rqvae/model --epochs 3
```

检查 `model/summary.json` 的验证损失。只有训练集参与标准化参数拟合和码本初始化，验证重构误差最低的一轮会保存为 `best.pt`。

### 3. 给全量商品编码

```bash
python3 -m rqvae.export --checkpoint artifacts/rqvae/model/best.pt \
  --data artifacts/rqvae/data/items.txt --output-dir artifacts/rqvae/output
python3 -m rqvae.evaluate --checkpoint artifacts/rqvae/model/best.pt --test-file artifacts/rqvae/data/test.txt > artifacts/rqvae/output/evaluation.json
```

导出使用全量向量，确保后面模拟用户行为时能查到每件商品。

## 检查结果与下一步

| 产物 | 用途 |
|---|---|
| `artifacts/rqvae/data/items.txt` | 全量商品向量，后续编码和交互模拟使用 |
| `artifacts/rqvae/model/best.pt` | 验证重构误差选出的最优模型 |
| `artifacts/rqvae/model/summary.json` | 训练配置与验证结果 |
| `artifacts/rqvae/output/evaluation.json` | 独立测试损失 |
| `artifacts/rqvae/output/semantic_ids.csv` | 可直接查看的商品与离散编码 |
| `artifacts/rqvae/output/catalog.json` | TIGER 使用的商品/SID 目录 |
| `artifacts/rqvae/output/metrics.json` | 重构与离散编码统计 |

确认训练和导出命令正常结束、上述文件生成，检查报告中的损失和编码统计。小规模模拟实验用于验证流程，不设“效果必须超过某阈值”的验收条件。SID 冲突消歧和映射指纹见 [SID 协议](../semantic_ids/README.md)。随后可按 [TIGER 示例](../tiger/guide.md#最小完整示例) 使用这套产物。

## 换成自己的数据

按[商品向量格式](../common/items/schema.md#从商品到训练样本)准备商品文件。在第 1 步中去掉 `--n-items 320`，用 `--source` 指定商品文件的实际路径。然后按第 2、3 步训练和导出。

## 调整训练规模

命令行训练固定使用三个码本，每个 64 个码字，至少需要 64 件训练商品。若要改变码本规模，可使用 [RQVAE 构造函数](model.py)。

`--epochs`、`--batch-size`、`--learning-rate` 控制训练；`--kmeans-iterations` 控制码本初始化；完整选项可执行 `python3 -m rqvae.train --help` 查看。模拟模式默认 10,000 个 128 维商品，最小示例通过 `--n-items` 缩小规模。
