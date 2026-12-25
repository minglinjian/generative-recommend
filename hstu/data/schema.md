# HSTU 数据协议与样本构造

[实验指南](../guide.md) · [排序样本](#排序样本) · [召回样本](#召回样本) · [推理输入与输出](#推理输入与输出)

## 从原始日志到训练样本

同一次曝光可以产生两种训练样本。**排序**在曝光前读取历史，预测每件候选会得到哪些反馈。**召回**在点击前读取历史，预测用户点击哪件商品。两者的历史截止时刻不同。

```mermaid
flowchart TD
    A["商品、曝光、反馈、时间规则"] --> B["按用户合并曝光和反馈，按时间排序"]
    B --> C["按曝光时间取历史"]
    B --> D["按点击时间取历史"]
    C --> E["排序样本：候选、三项标签和掩码"]
    D --> F["召回样本：点击位置和目标商品"]
```

下文用[示例日志](../guide.md#1-生成共享日志)中的请求 256 走一遍两条路线。用户 0 看到了 4 件商品，2,631 秒后点击了商品 5。

## 原始日志协议

[生成模拟日志](../guide.md#1-生成共享日志)后，两个准备入口默认读取 `artifacts/hstu/shared/events/`。四个文件均为 UTF-8 JSON Lines，每行一个完整对象，无注释或空行。时间戳用 Unix 秒，观察窗口用秒。`meta.txt` 恰好一行。反馈文件允许为空，但召回准备要求每个切分都有点击。

| 文件 | 必需字段与约束 |
|---|---|
| `items.txt` | `item_id`：唯一整数，可不连续；模拟器另写 `category`，模型不使用该字段 |
| `requests.txt` | `request_id`：唯一整数；`user_id`：整数；`timestamp`：非负 Unix 秒；`candidates`：非空、无重复且属于商品库的 ID 列表，全部视为已曝光 |
| `feedback.txt` | `request_id`、`item_id`：关联已有曝光候选；`action`：`click` / `favorite` / `purchase`；`timestamp`：不早于曝光且不晚于观察结束；同一曝光候选的同类反馈最多一次 |
| `meta.txt` | `version`：整数 1；`windows`：包含 `click`、`favorite`、`purchase` 的正整数秒数；`train_end`、`validation_end`、`observed_until`：严格递增的正整数 Unix 秒 |

在 `requests.txt` 和 `feedback.txt` 中按 `request_id` 找到以下两行。反馈通过请求找到用户，通过 `item_id` 找到候选。

```json
{"request_id":256,"user_id":0,"timestamp":1702684800,"candidates":[16,19,5,25]}
```

```json
{"request_id":256,"item_id":5,"action":"click","timestamp":1702687431}
```

### 导入自己的日志

在[排序准备命令](../ranking/guide.md#最小完整示例)或[召回准备命令](../retrieval/guide.md#最小完整示例)中，用 `--items`、`--requests`、`--feedback`、`--meta-file` 分别指定上表四个文件，另选空目录写入准备结果。用户和商品 ID 可以不连续。商品 ID 会映射到连续的内部索引，内部 0 留给补齐或空历史标记。

[MTGR](../../mtgr/data/schema.md#原始数据和切分) 复用原始日志格式，还需要商品类别和价格。它按用户窗口组织特征，需要单独准备数据。

## 用户事件序列与历史截取

每件曝光候选展开为一条 `exposure`，反馈按实际发生时间插入同一用户的序列。同秒事件按请求 ID、商品 ID、行为顺序排列，行为顺序为曝光、点击、收藏、购买。这个顺序只用于稳定存储，取历史时排除目标所在秒的所有事件。

请求 256 在用户 0 的原始事件序列中对应以下位置，下标从 0 开始。

| 下标 | 时间戳 | 事件 |
|---|---|---|
| 211～214 | 1702684800 | 商品 5、16、19、25 各曝光一次 |
| 215 | 1702687431 | 点击商品 5 |

**事件序列和候选列表的顺序有区别。** 同秒曝光在序列里按商品 ID 排列，排序标签仍按原请求的 `[16, 19, 5, 25]` 逐行对应。

### 准备后的共同字段

排序与召回分别写入 `artifacts/hstu/ranking/data/` 和 `artifacts/hstu/retrieval/data/`。各目录独立保存以下文件。

- `train.txt`、`validation.txt`、`test.txt` 每行保存等长的 `item_ids`、`actions`、`timestamps`。准备时取严格早于目标时刻的最近 `--max-history` 条事件，排除同秒事件。排序在末尾追加候选，召回只保留历史。空历史使用起始标记。
- `config.txt` 保存商品词表和历史上限。排序还保存训练集拟合的基线。
- 样本同目录的 `meta.txt` 是[样本清单](../../common/README.md#数据存储与样本协议)。`metadata.event_meta` 保留原始时间规则，`item_ids` 固定商品映射，`source_fingerprint` 绑定原始日志，`split_rule` 说明按请求还是点击切分。

验证和测试期间，模型权重固定，历史随时间向前滚动。更早的切分中已发生的事件也能进入历史。要查看实际截取的样本，见[查看训练样本](../../common/README.md#查看训练样本)。

## 排序样本

按曝光时间切分。训练、验证、测试区间依次为 `[0, train_end)`、`[train_end, validation_end)`、`[validation_end, observed_until)`。请求 256 在 `ranking/data/test.txt` 中有四行，共享 `request_id=256` 和同一段历史，`timestamps` 最后一项是曝光时间 1702684800。每行的 `item_id` 分别是 16、19、5、25，`labels` 和 `mask` 是该候选的三项标签和成熟标记。

1. **取历史。** 曝光前有 211 条事件，默认写入最近 20 条。
2. **判断标签是否成熟。** 每件候选对应一行，三列依次为点击、收藏、购买。若曝光时间加该行为的观察窗口不晚于所在切分的截止时间，`mask` 为真。示例窗口依次为 1 小时、1 天、7 天。
3. **填写标签。** 对成熟标签，窗口内发生反馈记 1，未发生记 0。商品 5 从曝光到点击相隔 2,631 秒，在 1 小时内，因此第三行是 `[1, 0, 0]`。未成熟标签统一填 0 且 `mask=false`，即使已观察到正反馈也跳过损失计算。准备训练集时剔除三项均未成熟的候选。

**标签成熟看切分截止时间，历史可见性看当前请求时间。** 例如第 10 天曝光，第 11 天购买，训练集截止到第 12 天。购买窗口要到第 17 天才结束，因此这次曝光的购买标签被掩码。第 13 天的请求仍可在历史中看到第 11 天的购买。

## 召回样本

按点击时间切分，训练和验证沿用上面的区间，测试区间包含右端点 `observed_until`。如果曝光和点击跨越切分边界，两条路线的样本会落入不同切分。请求 256 的点击在 `retrieval/data/test.txt` 中对应一行。

- `user_id=0`，点击时间 `timestamp=1702687431`，`target` 为从零开始的商品类别，本例中商品 5 对应 `target=5`。
- 点击前有 215 条事件，默认保存最近 20 条，包括本次请求的 4 条曝光。点击本身与同秒事件都不进入历史。

## 排序与召回的区别

| 对比项 | 排序 | 召回 |
|---|---|---|
| 一行样本对应什么 | 一个曝光候选，未收到反馈也保留 | 一次点击，没有点击就没有该目标 |
| 以哪个时刻切分和截取历史 | 曝光时间 | 点击时间 |
| 请求 256 的历史截止位置 | 211，排除本次曝光 | 215，包含点击前的 4 条曝光 |
| 监督信号 | 每件候选的三项标签及掩码 | 被点击的商品 ID |

## 推理输入与输出

训练时直接读取编码后的三列序列，推理时调用方直接提供截止时刻之前的 `history`，模型按权重中保存的历史长度截断。

- [排序请求](../../examples/hstu/ranking/request.txt)提供 `timestamp`、`history` 和 `candidates`。输出按 `item_id` 关联三项概率 `probabilities` 和加权分数 `score`。
- [召回快照](../../examples/hstu/retrieval/user_snapshots.txt)每行提供 `user_id`、`timestamp` 和 `history`。导出的 `vectors.pt` 保存 `user_vectors` 和 `item_vectors`，行号分别对应 `metadata.json` 的 `users` 和 `item_ids`。两组向量经过 L2 归一化，可直接计算点积。

## 源码导读

[synthetic.py](synthetic.py) 每天为每个用户随机曝光一组不重复的商品。每件商品独立抽取点击、收藏和购买，概率分别为 40%、20% 和 10%，反馈延迟在对应观察窗口内均匀抽取。[events.py](events.py) 读取日志并建立索引。

| 函数或类 | 具体负责什么 |
|---|---|
| `ItemIndex` | 把任意外部 Item ID 转成连续 embedding 索引；内部 0 有特殊用途 |
| `validate_candidates()` | 检查候选非空、不重复、都在 Item 库里 |
| `EventLog.load()` | 显式传入 `items`、`requests`、`feedback` 和 `meta_file` 四个路径。标准文件名可用 `event_paths(directory)` 生成 |
| `EventLog.__init__()` | 检查曝光/反馈是否合法，并建立便于查标签和查历史的索引 |
| `EventLog.references()` | 固定请求归属、严格历史截止位置及成熟标签 |
| `EventLog.examples()` | 调用公共切片逻辑展开指定长度样本，供手算测试和调试 |

`EventLog` 保留原始 `requests` 和 `feedback`。`index` 负责商品映射，`outcomes[(request_id, item_id, action)]` 记录反馈时间，`histories[user_id]` 保存完整事件，`history_times[user_id]` 保存对应时间戳，供二分查找历史边界。

[排序准备](../ranking/data/prepare.py)调用 `EventLog.references()`，[召回准备](../retrieval/data/prepare.py)调用 `click_references()`。[checks.py](checks.py) 在准备阶段核对目标时间、历史边界和标签。[sequences.py](sequences.py) 负责读取指定切分和用户历史。
