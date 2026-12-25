# MTGR、DIN 与蒸馏的用户窗口和候选特征

[MTGR 实验](../guide.md) · [DIN 实验](../../din/guide.md) · [蒸馏实验](../../distillation/guide.md)

三种实验共用 `artifacts/mtgr/data/`。准备程序按用户和时间聚合曝光与反馈，每行保存一个完整窗口。训练时直接把窗口中的 Token 转为张量。

## 原始数据和切分

`artifacts/mtgr/events/` 的四个原始文件沿用 [HSTU 原始日志字段](../../hstu/data/schema.md#原始日志协议)。`items.txt` 还必须提供非负整数 `category` 和有限正数 `price`，本实验将它们视为固定属性。

例如，商品记录可以写成 `{"item_id":10,"category":2,"price":29.5}`。如果类别或价格随时间变化，当前协议无法表达历史版本。直接把今天的快照用于过去的请求会引入未来信息。

模拟日志每天按 UTC 零点和中午各曝光一次，三种反馈的观察窗口为 HSTU 默认值的一半。这样可以在同一天内检查第二次请求能否读到第一次曝光后的反馈。

默认按 UTC 自然日组窗，窗口起点为 `timestamp // window_seconds * window_seconds`。窗口内按请求时间和请求 ID 排序。即使同一天跨越切分边界，也要分别组窗。请求可以使用前一切分已经发生的行为，不能看到同秒及未来事件。

## 从请求到用户窗口

[准备程序](prepare.py) 按曝光时间切分，再由 [WindowBuilder](windows.py) 在每个切分内合并相同 `user_id` 和 `window_start` 的请求。三个切分文件每行包含这两个字段和 `tokens` 数组。清单按窗口计数。

| Token 字段 | 含义 |
|---|---|
| `groups`、`timestamps` | 组编号和时间。按画像、静态历史、实时事件、候选排列，编号依次为 1 到 4 |
| `slots`、`numerics` | 画像槽位与数值向量。画像按点击、收藏、购买累计次数取 log(1+x)，各占一个 Token 的首列 |
| `item_ids`、`external_items`、`categories`、`actions` | 商品内部索引、外部 ID、类别编号和行为编号 |
| `request_ids` | 候选所属的曝光请求，非候选位置填 -1 |
| `labels`、`mask` | 按点击、收藏、购买排列的标签和成熟标记。仅候选的成熟标签参与监督 |

在 `artifacts/mtgr/data/test.txt` 中找到 `request_ids=256` 的候选。商品 16、19、5、25 各占一个 Token，商品 16 的标签为 `[0,0,1]`。

## 候选特征的五列

以请求 256 中商品 16 的 `numerics` 为例，数值保留四位小数。顺序由 [NumericFeatures](../schema.py) 定义。

| 下标 | 字段 | 示例值 | 来源 |
|---|---|---:|---|
| 0 | `time_sin` | 0.0000 | `sin(2π × (timestamp % 86400) / 86400)`，按 UTC 日内秒数计算 |
| 1 | `time_cos` | 1.0000 | 同一相位的余弦 |
| 2 | `exposure_count` | 1.0986 | 此前用户对该商品的曝光次数取 `log(1 + 次数)` |
| 3 | `click_count` | 1.0986 | 此前用户对该商品的点击次数作同样变换 |
| 4 | `price` | 3.2958 | 商品价格取 `log(1 + 价格)` |

[准备程序](prepare.py) 用完整可见前缀计算累计统计。`--max-history` 只截取窗口之前的静态事件，窗口内按各请求时刻保留实时前缀。整个窗口超过 `--max-tokens` 会报错。

样本同目录的 `meta.txt` 保存切分数量和指纹。`metadata` 中的 `event_meta` 是原始时间规则，`window_seconds` 是窗口长度，`items`、`item_ids`、`item_fingerprint` 绑定商品快照，`feature_version` 固定特征布局，`source_fingerprint` 绑定原始日志。

`config.txt` 保存商品索引、商品快照、历史上限、特征统计与训练基线。准备阶段的[特征拟合](../features.py)只用训练集，按 Token 语义组计算均值和标准差，常量维度的缩放值取 1。验证、测试和推理沿用训练统计。

## 单请求推理

`--request` 文件只写一行 JSON。下面按字段分行说明结构，可从[示例请求](../../examples/mtgr/request.txt)复制完整的一行再修改。

```text
user_id、request_id、timestamp、window_start
profile: [点击统计, 收藏统计, 购买统计]
history: [{item_id, action, timestamp}, ...]
candidates: [item_id, ...]
features: [[五维数值], ...]
```

历史按时间排序，所有事件严格早于请求。窗口开始前只需保留模型要求的历史尾部，窗口内必须提供截至请求前的完整事件。没有历史时传 `[]`。计数和价格按上表取 `log(1+x)`，不要再自行做训练标准化。

请求直接提供 `history`，每件候选的 `features` 顺序与训练样本的 `numerics` 一致。上游需提供已算好的 `profile` 和 `features`，截短的历史不足以重建全量统计。MTGR 与 DIN 均输出商品 ID、三项行为概率和均值分数。

## 蒸馏需要额外的标签文件吗？

无需额外标签。蒸馏复用同一批候选、特征统计和教师的 Token 上限。训练时用 `--teacher-checkpoint` 加载 MTGR，按候选位置生成[三种蒸馏信号](../../distillation/theory.md#三种方法分别传递什么)。
