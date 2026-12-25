# RQ-VAE 和 RQ-KMeans 的商品向量与语义编码

[RQ-VAE 实验](../../rqvae/guide.md) · [RQ-KMeans 实验](../../rqkmeans/guide.md) · [语义目录](../../semantic_ids/README.md)

两个量化器使用相同的商品格式。全量示例分别写入 `artifacts/rqvae/` 和 `artifacts/rqkmeans/`。下面的路径相对于各自的实验目录。

## 从商品到训练样本

`data/items.txt` 保存全部商品，导出时用它为全库编码。三个切分文件的 `embedding` 已按训练集统计量标准化，`items.txt` 保留原始向量。模拟时，`clustered` 模式从随机类别中心加上高斯噪声得到商品向量，`gaussian` 模式直接采样标准正态向量。自有数据用 `--source` 传入 UTF-8 JSON Lines 文件，每行一件商品。下例只展示一行。准备时至少需要 10 件商品，训练集商品数还必须达到每层码字数。

```json
{"item_id":10,"embedding":[0.2,-0.1,0.7]}
```

| 字段 | 类型 | 用途 |
|---|---|---|
| `item_id` | 唯一整数 | 关联原商品和导出的编码，可以不连续 |
| `embedding` | 非空数值数组 | 量化输入，所有商品维度相同，各分量必须有限 |

[准备程序](prepare.py) 随机按商品切分。指南的 320 件商品中，256 件参与拟合，验证和测试各 32 件，三个集合没有交集。标准化的均值和标准差只从训练向量计算。RQ-VAE 用验证重构误差选模，RQ-KMeans 在训练集拟合中心和偏置后由独立评估入口报告留出误差。

`data/meta.txt` 是[固定样本清单](../README.md#数据存储与样本协议)。`metadata` 内的 `input_dim` 是向量维度，`seed` 和 `split_rule` 记录随机种子和划分规则。导入时 `source` 是源文件路径，模拟时 `mode` 是生成分布。训练从同目录的 `config.txt` 读取均值与标准差，随权重保存供导出使用。

## 从导出结果反查商品

| 文件 | 如何读取 |
|---|---|
| `output/semantic_ids.csv` | 第一列 `item_id`，之后的 `sid_1`、`sid_2` 等列依次是各层原始码字。每列从 0 开始编号 |
| `output/catalog.json` | `item_ids[i]` 和 `codes[i]` 成对，`sizes` 为各层容量，`version` 和 `fingerprint` 用于格式和内容校验 |
| `output/metrics.json` | `num_items` 为商品总数，`unique_sids` 为不同原始码的数量。两者之差表示撞码后超出每组首件的商品数 |

全量示例中，商品 0 在 RQ-VAE 的原始码为 `[60, 12, 55]`，在 RQ-KMeans 中为 `[0, 0, 3]`。这两种编码会产生不同的商品映射。加载时按[消歧规则](../../semantic_ids/README.md#编码消歧与指纹)重建最后一位。下游应配套使用同一批商品的向量和对应量化器的目录。
