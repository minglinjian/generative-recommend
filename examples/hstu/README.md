# HSTU 推理输入示例

[返回 HSTU](../../hstu/README.md) · [返回项目入口](../../README.md)

本目录保存推理输入，不包含待预测标签，也不是训练数据目录。

| 示例 | 输入字段 | 如何运行 |
|---|---|---|
| [ranking/request.txt](ranking/request.txt) | timestamp、history、candidates | [候选排序](../../hstu/ranking/guide.md#最小完整示例) |
| [retrieval/user_snapshots.txt](retrieval/user_snapshots.txt) | user_id、timestamp、history | [向量生成](../../hstu/retrieval/guide.md#最小完整示例) |

TXT 为 UTF-8 JSON Lines，每行一个 JSON 对象。历史严格早于请求时间；时间为 Unix 秒，行为包括 exposure、click、favorite、purchase。商品 ID 必须属于模型的训练目录；输入允许空历史。

示例配合[共享日志生成命令](../../hstu/guide.md#1-生成共享日志)使用：默认种子 42，8 个用户、32 个商品、60 天日志。更换数据后需从相应历史构造自己的请求，不能假设示例 ID 仍有效。所有运行命令都在项目根目录执行。

原始曝光日志的完整字段、观察窗口和时间边界统一见[共享数据协议](../../hstu/data/schema.md#原始日志协议)。训练准备目录采用完整序列与目标引用，推理示例直接携带历史；查看训练时动态展开的样本见[公共调试方法](../../common/README.md#动态样本调试)。
