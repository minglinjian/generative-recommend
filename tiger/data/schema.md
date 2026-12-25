# TIGER 用户序列与下一件商品

[实验指南](../guide.md) · [商品向量与语义目录](../../common/items/schema.md)

## 从一条序列还原三种样本

打开 `artifacts/tiger/data/train.txt`，第一行记录用户 0 的首次预测。

```json
{"source": [44, 113, 143, 195], "target": 40, "inputs": [1, 35, 116, 134, 195], "labels": [35, 116, 134, 195, 2]}
```

用户 0 依次消费 19、40、16、166、151、304、297。准备程序按目标位置写入以下六条样本。

| 文件 | `position` | `history_end` | 可见历史 | `target` |
|---|---:|---:|---|---:|
| `train.txt` | 1 | 1 | 19 | 40 |
| `train.txt` | 2 | 2 | 19、40 | 16 |
| `train.txt` | 3 | 3 | 19、40、16 | 166 |
| `train.txt` | 4 | 4 | 19、40、16、166 | 151 |
| `validation.txt` | 5 | 5 | 19、40、16、166、151 | 304 |
| `test.txt` | 6 | 6 | 19、40、16、166、151、304 | 297 |

表中的位置和历史边界用于说明切分。文件中 `source` 是截取并编码后的历史，`inputs` 是起始标记和目标 SID，`labels` 是目标 SID 和结束标记。`target` 保留商品 ID 用于排名评估。准备时指定 `--max-history 2`，最后一行的历史就只含 151 和 304。

## 输入和校验

- 准备时可用 `--items` 读取商品向量模拟行为。每位用户随机选一件偏好商品，以 1 加上与它的余弦相似度作为抽样权重，允许重复交互。也可以用 `--sequences` 导入一个 JSON 对象。导入格式为 `{"version":1,"users":[{"user_id":0,"items":[19,40,16,166,151,304,297]}]}`。用户 ID 唯一，交互中的商品 ID 必须能在目录中查到。每个用户至少有四次交互，准备时从 `items` 提取历史和目标。
- `--catalog` 指定 `catalog.json`。历史和目标先按商品 ID 查语义码，再转为模型词表中的编号。生成后用同一目录把候选码还原成商品。
- 切分文件同目录的 `meta.txt` 记录切分数量和指纹。`metadata` 中的 `catalog_fingerprint` 绑定目录，`num_users` 为用户数，`baseline` 是训练前缀得到的热门商品列表，`split_rule` 记录末两次留出规则，`source_mode` 和可选的 `generator` 记录来源及模拟设置。
- 独立评估默认使用 `--test-file`，选用 `--split validation` 时读取 `--validation-file`。推理的 `--history` 直接传入按时间排列的商品 ID。

[目标构造](sequences.py) · [样本加载](dataset.py)
