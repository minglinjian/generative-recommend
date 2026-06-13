# MTGR、DIN 与蒸馏的用户窗口和候选特征

[MTGR 实验](../guide.md) · [DIN 实验](../../din/guide.md) · [蒸馏实验](../../distillation/guide.md)

三种实验共用 `artifacts/mtgr/data/`。从日志到训练批次要分清三个单位。原始日志记录曝光和反馈，准备后的每行样本对应一次请求，加载器再把同一用户在同一窗口内的多次请求合成一个训练样本。

## 原始数据和切分

`artifacts/mtgr/events/` 的四个原始文件沿用 [HSTU 原始日志字段](../../hstu/data/schema.md#原始日志协议)。`items.txt` 还必须提供非负整数 `category` 和有限正数 `price`，本实验将它们视为固定属性。

例如，商品记录可以写成 `{"item_id":10,"category":2,"price":29.5}`。如果类别或价格随时间变化，当前协议无法表达历史版本。直接把今天的快照用于过去的请求会引入未来信息。

默认按 UTC 自然日组窗，窗口起点为 `timestamp // window_seconds * window_seconds`。窗口内按请求时间和请求 ID 排序。即使同一天跨越切分边界，也要分别组窗。请求可以使用前一切分已经发生的行为，不能看到同秒及未来事件。

## 从请求到用户窗口

准备后的 `train.txt`、`validation.txt`、`test.txt` 每行对应一次曝光。三个文件先按曝光时间切分，[加载器](dataset.py) 再在各自切分内将相同 `user_id`、`window_start` 的请求合并成一个模型样本。

| 字段 | 类型 | 读取方式 |
|---|---|---|
| `request_id`、`user_id` | 整数 | 请求 ID 全局唯一，用户 ID 关联 `sequences.txt` 中的 `user_id` 和事件数组 `sequence` |
| `timestamp`、`window_start` | 整数秒 | 请求时间与窗口起点。起点为请求时间向下取整到 `window_seconds` 的整数倍 |
| `history_end` | 整数 | 严格早于请求的事件条数。请求 771 属于用户 3，可见事件止于 `sequence[632]`，不含下标 633 |
| `profile` | 数值数组 | 窗口起点之前，按点击、收藏、购买顺序对用户累计次数分别取 `log(1 + 次数)`，同一用户窗口共享 |
| `candidates` | 整数数组 | 实际曝光的商品 ID，组内不重复 |
| `features` | 数值矩阵 | 每个候选一行，按请求时点计算，列顺序见下表 |
| `labels`、`mask` | 0/1 矩阵、布尔矩阵 | 每行按点击、收藏、购买排列，只有掩码为真的成熟标签参与监督。详见[排序样本](../../hstu/data/schema.md#排序样本) |

### 对照请求 771 的候选与标签

先看 `test.txt` 的第一条请求，再按同一位置对照候选、特征和标签。以下取自全量脚本生成的请求 771。

| 候选下标 | `candidates[i]` | `labels[i]` | `mask[i]` |
|---|---:|---|---|
| 0 | 23 | [0, 0, 0] | [true, true, true] |
| 1 | 14 | [0, 0, 1] | [true, true, true] |
| 2 | 11 | [0, 0, 0] | [true, true, true] |
| 3 | 27 | [0, 0, 0] | [true, true, true] |

商品 14 对应第二行 `features[1]`，三个行为中只有购买为正。打乱候选顺序时，特征、标签和掩码必须同步移动。

## 候选特征的五列

以商品 23 的 `features[0]` 为例，数值保留四位小数。顺序由 [NumericFeatures](../schema.py) 定义。

| 下标 | 字段 | 示例值 | 来源 |
|---|---|---:|---|
| 0 | `time_sin` | -0.3756 | `sin(2π × (timestamp % 86400) / 86400)`，按 UTC 日内秒数计算 |
| 1 | `time_cos` | 0.9268 | 同一相位的余弦 |
| 2 | `exposure_count` | 2.8904 | 此前用户对该商品的曝光次数取 `log(1 + 次数)` |
| 3 | `click_count` | 1.7918 | 此前用户对该商品的点击次数作同样变换 |
| 4 | `price` | 3.6376 | 商品价格取 `log(1 + 价格)` |

[准备程序](prepare.py) 用完整可见前缀计算累计统计。`--max-history` 只截取窗口之前的静态事件，窗口内按各请求时刻保留实时前缀。整个窗口超过 `--max-tokens` 会报错。

序列同目录的 `meta.txt` 保存切分数量和指纹。`metadata` 中的 `event_meta` 是原始时间规则，`window_seconds` 是窗口长度，`items`、`item_ids`、`item_fingerprint` 绑定商品快照，`feature_version` 固定特征布局，`source_fingerprint` 绑定原始日志。

[特征拟合](../features.py)只用训练集，按 Token 语义组计算均值和标准差，常量维度的缩放值取 1。验证、测试和推理沿用训练统计。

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

请求直接提供 `history`，省去 `history_end`、`labels`、`mask`。其余请求字段和特征顺序保持一致。上游需提供已算好的 `profile` 和 `features`，截短的历史不足以重建全量统计。MTGR 与 DIN 均输出商品 ID、三项行为概率和均值分数。

## 蒸馏需要额外的标签文件吗？

无需额外生成标签文件。DIN 基线直接学习真实标签。蒸馏还读取 `--teacher-checkpoint` 指定的 MTGR 权重，沿用教师的历史与窗口长度限制，并核对商品索引和训练特征统计。教师在训练时按同一批候选生成信号，`logit` 使用预测分数，`feature` 对齐候选表示，`relation` 按请求比较候选关系。
