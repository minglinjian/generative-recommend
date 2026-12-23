# SID 目录与词表协议

[返回项目入口](../README.md) · [商品向量与语义编码字段](../common/items/schema.md)

本模块连接商品量化和生成推荐。SID（语义 ID）是商品的多级离散编码；Catalog 是商品 ID 与 SID 的可校验映射，Vocabulary 将 SID 各位置的码字变成模型 token。它不单独训练，也不提供 CLI。

## 如何使用

先完成 [RQ-VAE](../rqvae/guide.md#最小完整示例) 或 [RQ-KMeans](../rqkmeans/guide.md#最小完整示例) 的导出，得到 `catalog.json`；将它传给 [TIGER](../tiger/guide.md#最小完整示例) 或 [OneRec](../onerec/guide.md#完整实验) 的数据准备入口。模拟用户行为时还要传入同一批商品的 `data/items.txt`。直接使用量化模块导出的文件，不手工拼写 Catalog。

完成 RQ-VAE 示例后，可在项目根目录运行以下 Python 代码检查映射：

```python
from semantic_ids.catalog import Catalog

catalog = Catalog.load("artifacts/rqvae/output/catalog.json")
item = catalog.item_ids[0]
sid = catalog.item_to_sid[item]
tokens = catalog.vocabulary.encode(sid)
assert catalog.vocabulary.decode(tokens) == sid
assert catalog.sid_to_item[sid] == item
print(item, sid, tokens, catalog.fingerprint)
```

加载成功说明版本、字段与映射指纹通过校验；两个断言检查 SID/token 和商品/SID 的往返。选择 RQ-KMeans 时替换为它导出的路径。

## 编码、消歧与指纹

量化模型可能把不同商品映射到同一串原始码字。Catalog 对所有商品统一追加一位消歧位：无冲突商品为 `0`，同编码组按 Item ID 升序编号 `0, 1, ...`，保证 SID 等长且可唯一反查商品。

例如商品 10 和 20 的原始编码都是 `(2, 5, 1)`，进入目录后分别得到 `(2, 5, 1, 0)` 和 `(2, 5, 1, 1)`。最后一位用于区分商品，不是新学习出的语义层。

`catalog.json` 保存版本、商品 ID、原始 codes、每层容量 sizes 和完整映射的 SHA-256 指纹。消歧位在加载时确定性重建；量化导出的 `semantic_ids.csv` 保存原始码字，不应将它直接当作含消歧位的最终 token 序列。

更改码本或商品库后，重新导出 Catalog，并重新准备、训练下游模型。TIGER 保存配套目录，推理时不能混用另一套目录，即使商品数量相同。

## 词表与源码入口

[Catalog](catalog.py) 提供加载、保存、CSV 导入、商品映射和历史编码；`encode_history(history, max_history)` 截取最近商品后展开它们的 SID token，历史必须非空且商品已知。

[Vocabulary](vocabulary.py) 为每个 SID 位置分配互不重叠的 token 区间。`0/1/2` 分别保留给 PAD/BOS/EOS（补齐/开始/结束标记），码字 token 从 3 开始；不同位置相同的码字数值对应不同 token。`encode()` 与 `decode()` 校验长度和各位置容量，特殊 token 不属于普通 SID 码字。

[PrefixTree](prefix_tree.py) 只索引合法商品前缀及完整 Token 到商品的映射。[TIGER](../tiger/README.md) 在商品末尾预测 EOS，[OneRec](../onerec/README.md) 则保留列表上下文，插入下一个 BOS。

## 代码组织

```text
semantic_ids/
├── catalog.py       # 建立商品与消歧后语义 ID 的映射
├── vocabulary.py    # 分配各码位的词表区间和特殊符号
└── prefix_tree.py   # 按前缀查找合法的下一码字
```
