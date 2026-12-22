# RQ-KMeans 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../common/items/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

打开 `artifacts/rqkmeans/output/metrics.json`，先看 `unique_sids` 和 `num_items`，再看每层 `codebook_usage`。即使每层都用到了所有码字，完整编码仍可能重复。

## 最小完整示例

直接从商品向量拟合多层聚类中心，无需 RQ-VAE 权重。示例用 3 层码本，每层 4 个码字，最多只有 4³ = 64 种原始编码。320 件商品必然有编码冲突，导出时由目录增加消歧信息。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 固定商品切分

```bash
python3 -m rqkmeans.data.prepare --output-dir artifacts/rqkmeans/data --n-items 320
```

查看 `data/items.txt`，确认有 320 行。仅训练集参与拟合。

### 2. 在每层做平衡聚类，把残差传给下一层

[拟合程序](model.py)从标准化后的训练向量开始。每层先用 Sinkhorn 计算平衡的软分配，按分配权重更新中心，直到收敛或达到 `--iterations` 上限。再用最终中心和偏置为每件商品选一个码字，减去对应中心。下一层只拟合剩余的误差。

```bash
python3 -m rqkmeans.train \
  --train-file artifacts/rqkmeans/data/train.txt \
  --output-dir artifacts/rqkmeans/model --codebook-size 4 --iterations 5
```

在 `model/history.json` 中找每层 `final` 为真的记录，查看 `center_converged` 和 `residual_mse`。`model.pt` 保存最终中心、偏置和标准化参数。验证集和测试集用于报告误差，程序没有按验证集挑选轮次。

### 3. 导出全量目录

```bash
python3 -m rqkmeans.export --checkpoint artifacts/rqkmeans/model/model.pt \
  --data artifacts/rqkmeans/data/items.txt --output-dir artifacts/rqkmeans/output
python3 -m rqkmeans.evaluate --checkpoint artifacts/rqkmeans/model/model.pt --validation-file artifacts/rqkmeans/data/validation.txt --test-file artifacts/rqkmeans/data/test.txt > artifacts/rqkmeans/output/evaluation.json
```

核对 `output/semantic_ids.csv` 与商品 ID，再用 `output/catalog.json` 交给下游。

## 换成自己的数据与参数

按[商品向量格式](../common/items/schema.md#从商品到训练样本)准备商品文件。在第 1 步中去掉 `--n-items 320`，用 `--source` 指定商品文件的实际路径。已有 RQ-VAE 准备的同批商品时可直接复用其数据目录，跳过第 1 步。

第 2 步的三个切分文件和第 3 步的 `--data` 都要指向选定的数据目录。导出时加载第 2 步生成的 `model.pt`。

`--codebook-size` 控制每层码字数，`--iterations` 控制中心更新次数；其余参数见 `python3 -m rqkmeans.train --help`。默认使用三个码本，每个 64 个码字，最多更新 30 次。训练商品数不能少于每层码字数。

## 连接生成模型

输出遵循 [SID/Catalog 协议](../semantic_ids/README.md)。若使用本模块连接 TIGER，把 [TIGER 示例](../tiger/guide.md#最小完整示例) 中 RQ-VAE 的 Catalog 路径替换为 `artifacts/rqkmeans/output/catalog.json`，商品路径替换为 `artifacts/rqkmeans/data/items.txt`；更换量化目录后需要重新准备和训练 TIGER。

[OneRec 实验指南](../onerec/guide.md#完整实验)默认使用这套路径。
