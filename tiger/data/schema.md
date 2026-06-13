# TIGER 用户序列与下一件商品

[实验指南](../guide.md) · [商品向量与语义目录](../../common/items/schema.md)

## 从一条序列还原三种样本

打开 `artifacts/tiger/data/sequences.txt`。全量示例的第一行是用户 0 按时间排列的商品 ID。

```json
{"user_id":0,"sequence":[252,35,120,35,131]}
```

下面是这个用户在三个切分中的全部目标。历史由加载器动态截取，表中展示未截短的结果。

| 文件 | `position` | `history_end` | 可见历史 | `target` |
|---|---:|---:|---|---:|
| `train.txt` | 1 | 1 | 252 | 35 |
| `train.txt` | 2 | 2 | 252、35 | 120 |
| `validation.txt` | 3 | 3 | 252、35、120 | 35 |
| `test.txt` | 4 | 4 | 252、35、120、35 | 131 |

每行的 `user_id` 是关联序列的整数键。`position` 是从 0 开始的目标下标，`target` 是该位置的商品 ID。`history_end` 是历史右侧开区间边界，在 TIGER 中等于 `position`。如果 `--max-history 2`，最后一行只看到 `sequence[2:4]`，即 `[120, 35]`。商品可重复出现。

## 输入和校验

- 准备时可用 `--items` 读取商品向量模拟行为，或用 `--sequences` 导入一个 JSON 对象。导入格式为 `{"version":1,"users":[{"user_id":0,"items":[252,35,120,35,131]}]}`。用户 ID 唯一，交互中的商品 ID 必须能在目录中查到。每个用户至少有四次交互，准备后 `items` 写成 `sequence`。
- `--catalog` 指定 `catalog.json`。历史和目标先按商品 ID 查语义码，再转为模型词表中的编号。生成后用同一目录把候选码还原成商品。
- `--sequences-file` 同目录的 `meta.txt` 记录切分数量和指纹。`metadata` 中的 `catalog_fingerprint` 绑定目录，`num_users` 为用户数，`baseline` 是训练前缀得到的热门商品列表，`split_rule` 记录末两次留出规则，`source_mode` 和可选的 `generator` 记录来源及模拟设置。
- 独立评估默认使用 `--test-file`，选用 `--split validation` 时读取 `--validation-file`。推理的 `--history` 直接传入按时间排列的商品 ID。

[目标构造](sequences.py) · [样本加载](dataset.py)
