# OneRec 数据字段与样本构造

[实验指南](../guide.md) · [V1 原理](../v1/theory.md) · [V2 原理](../v2/theory.md)

V1 和 V2 共用 `artifacts/onerec/shared/data/` 下的会话数据。每个 `.txt` 文件都是每行一个 JSON 对象，`catalog.json` 整个文件是一个 JSON 对象。

## 还原一次测试请求

默认模拟 32 个用户，每位用户 28 次请求，每屏 5 条视频。以全量脚本生成的第一条测试请求为例。

1. 在 `test.txt` 读取用户 0 的会话 27。请求时间为 13770 秒，`history_end` 为 135。
2. 直接查看同一行的 `history` 和 `context`。准备时仅使用请求前已成熟的 135 条曝光，最近 20 条进入短期窗口，更早的曝光中至多保留 100 条有效行为。
3. 当前展示的 5 条视频记录在 `target` 中，它们的反馈只能用于本次标签和未来请求。准备程序把本次请求可见的输入单独保存到 `request.txt`，可用 `onerec.eval.export --request` 重放。

## train.txt、validation.txt、test.txt

`train.txt` 每行是一条达到 `--min-reward` 的监督样本。`user_id` 标识用户，`profile` 是按字段顺序排列的画像，`short` 和 `long` 每行拼接商品码和行为特征。`inputs` 在每件商品前插入起始标记，`labels` 在商品间插入忽略位。两者长度相同。

`config.txt` 提供词表大小、SID 长度、列表长度、历史窗口和目录指纹。训练只需将输入和标签转为张量并补齐变长序列。`validation.txt` 和 `test.txt` 保留全部有效请求，额外包含真实曝光、反馈和未展平的商品码 `codes`，用于选模和独立评估。

[切分时](sessions.py)，只有请求前已有历史、反馈不晚于训练截止时刻成熟的曝光才能成为有效训练会话。奖励训练和偏好采样保留低奖励会话，监督训练与单商品对照只使用达到 `--min-reward` 的会话。

| 其他训练文件 | 内容和用途 |
|---|---|
| `reward_train.txt` | 有效训练会话的编码特征、`codes` 和 `reward`，用于奖励预测 |
| `requests_train.txt` | 有效训练请求的历史、上下文和曝光信息，供 V1 按当前策略生成偏好对 |
| `tiger_train.txt` | 每个达标会话按目标商品展开，每件一行，用于单商品对照 |

以下字段见 `requests_train.txt` 和两个留出切分。

| 字段 | 类型 | 含义与用途 |
|---|---|---|
| `user_id` | 整数 | 请求所属用户 |
| `session_id` | 整数 | 全局唯一的请求 ID，关联 `sessions.txt` |
| `timestamp` | 整数 | 请求开始时间，用于计算注册天数与行为时距 |
| `history_end` | 整数 | 请求前可用的历史条数，也是切片右边界，不含该位置 |
| `history` | 整数数组 | 最近有效观看的商品 ID，全部跳过时使用最近曝光 |
| `context` | 对象 | 用户 ID、请求时间、画像分桶、短期曝光、长期行为与跳过阈值 |
| `target` | 整数数组 | 实际展示的视频 ID，保留展示顺序，长度固定、组内不重复，包含被跳过的视频 |
| `relevance` | 浮点数数组 | 每项在 0 到 1 之间，位置与 `target` 一一对应。正分项用于计算召回率等指标，分值用于计算 NDCG |
| `reward` | 浮点数 | 所有逐项分数的算术平均值。生成模型的监督训练和对齐阶段的 NTP 默认筛选奖励至少为 0.4 的样本。奖励模型用全部训练样本预测这个值，偏好对齐从有效训练请求生成候选 |

## 用户画像与模拟状态

`users.txt` 每个用户一行。导入日志时可用 `--profiles` 指定同格式文件，用户集合须与会话一致且 ID 唯一。未提供画像时，用户 ID 从日志提取，缺失的类别使用 0。静态属性应在首次曝光时已知，不能用全期统计回填。

```json
{"user_id":7,"age_group":3,"gender":1,"city_level":2,"device_type":1,"register_timestamp":0}
```

年龄段、性别、城市等级和设备类别是教学用类别编号，分别从 1 编到 6、2、5、3。注册时间与曝光使用同一秒级时间轴，模拟起点为 0，负值表示更早注册。注册天数和活跃度在请求时计算。模拟用户的长期兴趣混合个人兴趣和年龄组随机方向，不代表真实人群特征。

以默认生成的 `artifacts/onerec/shared/data/train.txt` 第一条请求为例，用户 0 的年龄段、性别、城市等级和设备类别为 `[1, 2, 2, 2]`。请求时已注册 963 天，之前有 5 次有效观看。[画像组装代码](dataset.py) 将两项分别分到第 6 桶和第 3 桶。按模型字段顺序拼接后，这条请求对应的 `source.profile` 行是 `[1, 2, 2, 2, 6, 3]`。

`simulator.txt` 仅在模拟数据中生成，每行保存一位用户的静态画像 `profile` 和训练截止时已成熟的曝光 `events`。V2 模拟器用它初始化用户。监督训练直接读取样本中的上下文。

短期窗口包含快速跳过。长期窗口先排除整段短期曝光，再筛选观看达到阈值或点赞的记录。两路按事件互斥，允许同一视频在不同时间重复出现。

`request.txt` 每行结构如下。推理入口一次接收一行，`events` 只放已成熟的历史，按时间从早到晚提供。注册时间和静态类别可缺省。

```json
{"profile":{"user_id":7,"age_group":3},"timestamp":201,"events":[{"item_id":12,"duration":45,"watch":38,"liked":true,"timestamp":100,"mature_at":200},{"item_id":35,"duration":60,"watch":1,"liked":false,"timestamp":100,"mature_at":200}]}
```

## 特征分桶协议

特征协议与样本字段集中在 [schema.py](schema.py)，训练、偏好重放、模拟曝光和在线推理共用。

| 常量 | 含义 |
|---|---|
| `CATEGORIES` | 静态画像类别数：年龄段 6、性别 2、城市等级 5、设备类型 3。取值从 1 开始，0 为未知或补齐 |
| `REGISTRATION`、`ACTIVITY` | 注册天数和活跃观看次数的分桶边界，动态画像在请求时计算，未知值为 0 |
| `SECONDS`、`COMPLETION` | 观看时长和时距的秒级分桶边界、观看比例的比值分桶边界；`DAY` 为一天的秒数 |
| `PROFILE_GROUPS`、`PROFILE_FIELDS` | 画像按（年龄+性别）、（城市+设备）、（注册+活跃）三组投影；字段顺序即模型输入顺序 |
| `PROFILE_SIZES`、`BEHAVIOR_SIZES` | 各画像字段和行为特征的取值上限：分桶字段为边界数加 1，静态类别为类别数，布尔字段为 2；0 保留给未知或补齐 |
| `FeatureConfig` | 长短期窗口上限与跳过阈值，准备样本与模型位置表共用同一配置 |
| `FeatureBatch` | 模型接收用户 ID、画像、短期曝光和长期行为。 |

[validate_profile](schema.py) 在准备时校验画像类别范围与注册时间；[behavior_fields](schema.py) 把一次成熟反馈转为各行为特征的分桶索引，取值从 1 开始。短长期窗口的分桶规则见上文"用户画像与模拟状态"。

## 原始会话与切分规则

`sessions.txt` 每行记录一次原始曝光。模拟和导入使用同一格式。下面是[自有数据导入示例](../guide.md#接入自己的会话)中的一行，展示两条视频。单独这一行无法构成训练集，因为首次曝光还没有观看历史。

```json
{"user_id":7,"session_id":101,"timestamp":100,"mature_at":200,"videos":[{"item_id":12,"duration":45,"watch":38,"liked":true},{"item_id":35,"duration":60,"watch":1,"liked":false}]}
```

- 用户、会话和视频 ID 均为整数，会话 ID 全局唯一。每组视频数量固定、组内无重复，所有视频均在目录中。
- 时间以非负整数秒表示。反馈成熟时间晚于曝光，同一用户的窗口不能重叠。每个视频的观看时长不能超过视频时长，全组累计观看时长不能超过窗口长度。
- 按请求开始时间切分，恰好到达训练或验证截止时间的请求进入下一段。达到测试截止时间的请求不再作为目标。目标必须有已成熟的历史曝光，且反馈在所在段结束前或结束时成熟。跨界反馈成熟后才能进入后续历史。

### 会话字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `user_id`、`session_id` | 整数 | 用户 ID 和请求 ID |
| `timestamp` | 整数 | 请求开始时间，单位为秒，决定所属切分 |
| `mature_at` | 整数 | 反馈可用时间，单位为秒。只有已有历史且反馈在本段截止时已成熟的请求才会成为目标样本 |
| `videos` | 对象数组 | 按展示顺序排列，每项包含以下四个字段 |
| `videos[].item_id` | 整数 | 视频 ID，关联商品向量和语义目录 |
| `videos[].duration` | 正整数 | 视频总时长，单位为秒 |
| `videos[].watch` | 非负整数 | 实际观看秒数，不超过视频总时长 |
| `videos[].liked` | 布尔值 | 是否点赞 |

[逐项打分代码](sessions.py) 对观看时长、观看比例、点赞和未跳过四项做加权平均。默认权重依次为 0.35、0.35、0.2、0.1。例如视频 145 时长 33 秒，观看 22 秒，未点赞，达到未跳过阈值。它的分数为 `0.35 × (22 / 60) + 0.35 × (22 / 33) + 0.2 × 0 + 0.1 × 1 ≈ 0.4617`。时长项最多计 1，自定义权重时加权和还要除以权重总和。

## items.txt 与 catalog.json

两个文件都来自同一批商品。用 `item_id` 关联，不能把商品 ID 当作数组下标。

| 文件 | 字段 | 含义 |
|---|---|---|
| `items.txt` | `item_id`、`embedding` | 每行一个整数 ID 和一个等维数值向量。模拟曝光和评估列表多样性会用到向量 |
| `catalog.json` | `item_ids`、`codes` | 第 i 个商品 ID 对应第 i 组原始量化码 |
| `catalog.json` | `sizes` | 各层码本容量，原始码每一位从 0 开始，小于对应容量 |
| `catalog.json` | `version`、`fingerprint` | 目录格式版本和映射内容指纹，用于检查目录与权重是否匹配 |

例如视频 145 的原始码是 `[3, 2, 2]`。[语义目录](../../semantic_ids/README.md) 为原始码相同的视频按 ID 升序追加消歧位，得到 `[3, 2, 2, 6]`。词表再将其编码为模型使用的 token ID `[6, 9, 13, 21]`。[列表编码](dataset.py) 在准备时生成已编码样本，[批次组装](../features/batching.py) 在训练时将样本转为张量并补齐，模型把历史送入编码器、把右移目标送入解码器。

## meta.txt

准备目录中的离线清单只有一行，训练无需读取。

| 字段 | 含义 |
|---|---|
| `version`、`task` | 样本协议版本和任务标识，本模块任务为 `onerec_context` |
| `counts`、`fingerprints` | 按切分记录样本条数和内容指纹。默认训练、验证、测试分别为 667、32、32 条。奖励模型另有 800 条全量训练曝光 |
| `metadata.users`、`metadata.windows` | 用户画像指纹、长短期窗口上限与跳过阈值 |
| `metadata.rules.size`、`cutoffs` | 每次展示的视频数和三个切分依次结束的时间（秒） |
| `metadata.rules.weights` | `watch`、`completion`、`like`、`skip` 的权重，其中 `skip` 对未跳过的视频加分 |
| `metadata.rules.duration_cap`、`skip_seconds` | 观看时长归一化上限和未跳过阈值（秒） |
| `metadata.simulation` | 模拟用户数 `users`、每人请求数 `sessions` 和随机种子 `seed`，导入日志时为 `null` |
| `metadata.catalog`、`sessions`、`items` | 语义目录、原始会话和商品向量的内容指纹 |
| `metadata.storage`、`metadata.max_history`、`metadata.simulator` | 样本存储格式、商品历史上限和可选的模拟初始状态指纹 |

## 对齐阶段的 pairs_*.txt

V1 每轮对齐在 `v1/alignment/` 下保存一个文件，例如 `pairs_1.txt`。一行对应一个请求的两份候选列表，列表顺序保存在 `chosen` 和 `rejected` 中。每行的 `session_id` 关联训练请求，`history` 是商品历史，`context` 保存本次请求的画像分桶和两段曝光，供当前策略和参考策略重放。生成模型为同一历史给出多个候选列表，奖励模型选出预测分最高的 `chosen` 和最低的 `rejected`。两者的预测分分别是 `chosen_reward` 和 `rejected_reward`，与原始曝光的实测反馈分开记录。只有分差 `margin` 大于 `--min-margin` 的样本才参与 DPO。NTP 独立读取通过奖励阈值的训练会话，目标为原始 `target`。
