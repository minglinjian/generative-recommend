# 多任务样本、标签与预测

[实验指南](../guide.md) · [生成代码](prepare.py) · [样本加载](dataset.py)

`artifacts/multitask/data/` 的 `train.txt`、`validation.txt`、`test.txt` 均为每行一个 JSON 对象。全量脚本按固定种子打乱 1000 条样本后依次分配 800、100、100 条。不同优化方法复用同一批样本。

## 先确定每一列的任务

从 `meta.txt` 读取 `metadata.task_types`，按相同下标关联标签、预测和指标。任务类型由准备数据时的 `--mode` 决定。训练时的 `--method` 只改变优化策略。

| 模式 | 三列标签的顺序 | 逐列查看的测试指标 |
|---|---|---|
| `binary` | 三个二分类 | 三列都看准确率 |
| `regression` | 三个回归 | 三列都看均方根误差 |
| `mixed` | 二分类、二分类、回归 | 前两列看准确率，第三列看均方根误差 |

## 读一行测试数据

下面是默认混合模式下的第一条测试样本，数值保留三位小数。

```json
{"sample_id":434,"features":[0.328,-0.224,0.634,1.271,0.526,-0.089,0.084,-0.551],"targets":[1.0,1.0,-2.951]}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `sample_id` | 整数 | 打乱前的样本编号，跨切分唯一，关联预测结果 |
| `features` | 浮点数组 | 模型输入，长度与清单的 `input_dim` 一致。模拟器用前两列生成共享信号，第 3 至 5 列分别提供各任务的私有信号 |
| `targets` | 数值数组 | 顺序与 `task_types` 一致。二分类列仅取 0 或 1，回归列为有限实数 |

样本 434 的前两项是正例，第三项是回归目标。查看 `artifacts/multitask/predictions.txt` 中同一 `sample_id` 的 `predictions`，前两列给出概率，第三列给出连续预测值。导出只要求 `features`，缺少编号时输出的 `sample_id` 为 `null`。

## meta.txt

训练从同目录的 `config.txt` 读取 `task_types`。`meta.txt` 仅用于离线检查。`counts` 和 `fingerprints` 按切分记录条数和内容指纹。`metadata` 的 `task_types` 决定每列标签对应的损失，`mode` 是任务组合，`input_dim` 是特征维度。不要仅凭某行数值判断任务类型。

模拟参数中，`seed` 控制随机生成和打乱，`correlation` 控制共享信号混合权重，`noise` 控制噪声强度。仅当第三个任务为回归时，`scale` 才放大该列的目标。
