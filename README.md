# 生成式推荐实践

用 PyTorch 从商品向量出发，学习怎样生成下一件商品、整组推荐，以及怎样给已有候选排序。示例使用小规模模拟数据，在 CPU 上即可运行。模拟数据用于核对样本构造、损失计算和推理结果。随机反馈上的指标无法说明模型在真实业务中的效果。

## 从哪里开始

**第一次做生成式推荐**，先完成[环境准备](#环境准备)，然后用 [RQ-VAE](rqvae/guide.md#最小完整示例) 把商品向量转成一串离散编码，也就是语义 ID（SID）。接着用 [TIGER](tiger/guide.md#最小完整示例) 生成下一件商品。第一次看到推荐结果后，试着换一段历史，看看候选怎样变化。

已经有明确目标时，可以直接选择一条路线。

| 我想做什么 | 建议的操作顺序 |
|---|---|
| 生成一整屏推荐 | [RQ-KMeans 生成目录](rqkmeans/guide.md) → [OneRec 列表生成与偏好对齐](onerec/README.md) |
| 学习多行为序列 | [准备一次 HSTU 日志](hstu/guide.md) → 选[候选排序](hstu/ranking/guide.md)或[向量生成](hstu/retrieval/guide.md) |
| 比较两个精排模型 | [准备共享数据](mtgr/guide.md#1-准备共享数据) → 分别训练 [MTGR](mtgr/guide.md#最小完整示例) 和 [DIN](din/guide.md)，在相同测试请求上比较 |
| 检验蒸馏能否改善 DIN | 复用上述数据 → [训练或加载 MTGR 教师，再训练 DIN 学生](distillation/guide.md#最小完整示例) → 与独立训练的 DIN 基线比较 |
| 研究多个目标如何共同训练 | 直接运行[多任务优化实验](multitask/guide.md)，无需先训练推荐模型 |

RQ-VAE 和 RQ-KMeans 都能为 TIGER 和 OneRec 提供语义 ID。更换量化方式时，请同时切换商品向量和配套目录，重新准备并训练下游模型。

## 模块导航

每个模块的 README 列出代码结构。按输入查数据协议，按模型查实验步骤和原理。

| 输入来源 | 数据字段与样本构造 | 哪些实验可以复用 |
|---|---|---|
| 商品向量 | [商品切分与编码目录](common/items/schema.md) | RQ-VAE 和 RQ-KMeans 可共用准备数据，各自拟合和导出目录 |
| 商品交互或视频会话 | [TIGER 单品目标](tiger/data/schema.md) · [OneRec 列表目标](onerec/data/schema.md) | 可共用商品目录，分别准备交互序列和曝光会话 |
| 曝光与反馈 | [HSTU 排序和召回](hstu/data/schema.md) | 共用原始日志，分别按曝光和点击构造目标 |
| 带类别和价格的曝光日志 | [用户窗口与候选特征](mtgr/data/schema.md) | MTGR、DIN 和蒸馏共用同一份准备数据 |
| 固定维度的特征与标签 | [多任务样本](multitask/data/schema.md) | 六种策略共用同一份切分 |

### 按模型查找实验与原理

| 模块介绍 | 能学到什么 | 怎么操作 | 为什么这样做 |
|---|---|---|---|
| [RQ-VAE](rqvae/README.md) | 用神经网络把商品向量压缩成语义 ID | [实验指南](rqvae/guide.md) | [算法原理](rqvae/theory.md) |
| [RQ-KMeans](rqkmeans/README.md) | 用平衡聚类生成同一格式的商品编码 | [实验指南](rqkmeans/guide.md) | [算法原理](rqkmeans/theory.md) |
| [TIGER](tiger/README.md) | 根据历史预测下一件商品 | [实验指南](tiger/guide.md) | [算法原理](tiger/theory.md) |
| [OneRec](onerec/README.md) | 生成有序列表并学习列表偏好 | [V1](onerec/v1/guide.md) · [V2](onerec/v2/guide.md) | [V1](onerec/v1/theory.md) · [V2](onerec/v2/theory.md) |
| [HSTU](hstu/README.md) | 从多行为日志学习兴趣，选择排序或向量路线 | [实验指南](hstu/guide.md) | [算法原理](hstu/theory.md) |
| [HSTU 排序](hstu/ranking/README.md) | 对已有候选预测点击、收藏和购买概率 | [实验指南](hstu/ranking/guide.md) | [算法原理](hstu/ranking/theory.md) |
| [HSTU 向量生成](hstu/retrieval/README.md) | 预测下一次点击，导出用户和商品向量 | [实验指南](hstu/retrieval/guide.md) | [算法原理](hstu/retrieval/theory.md) |
| [MTGR](mtgr/README.md) | 合并同一用户的多次请求，按时点打分 | [实验指南](mtgr/guide.md) | [算法原理](mtgr/theory.md) |
| [DIN](din/README.md) | 针对每件候选提取相关兴趣 | [实验指南](din/guide.md) | [算法原理](din/theory.md) |
| [知识蒸馏](distillation/README.md) | 用 MTGR 指导 DIN，比较三种蒸馏方法 | [实验指南](distillation/guide.md) | [算法原理](distillation/theory.md) |
| [多任务优化](multitask/README.md) | 比较六种损失加权和梯度更新策略 | [实验指南](multitask/guide.md) | [算法原理](multitask/theory.md) |

## 共享组件与输入协议

- [商品目录与词表](semantic_ids/README.md) 解释编码冲突、消歧和目录指纹。
- [生成组件](generation/README.md) 介绍 TIGER 与 OneRec 共用的编码解码器和束搜索。
- [曝光与反馈日志](hstu/data/schema.md) 定义事件时间和标签成熟规则，[推理示例](examples/hstu/README.md) 提供两种 HSTU 请求。
- [公共工具](common/README.md) 介绍样本存储、历史截取和批次调试。

## 环境准备

需要 Python 3.9 或更高版本，依赖以 [pyproject.toml](pyproject.toml) 为准。进入含本 README 和 pyproject.toml 的项目根目录后执行：

```bash
python3 -m venv /tmp/generative-recommend-venv
source /tmp/generative-recommend-venv/bin/activate
python3 -m pip install -e '.[dev]'
python3 -m pytest -q
```

以上是 macOS/Linux shell 命令。虚拟环境放在 `/tmp`，系统清理后可重新创建；已有环境可直接安装依赖。文档示例默认 CPU，无需准备 GPU。后续所有命令都在项目根目录执行。

## 通用运行约定

- 在项目根目录运行命令。先[准备样本](common/README.md#数据存储与样本协议)，再训练、评估和导出。训练集拟合参数，验证集选模或调参，测试集只用于独立评估。
- 权重文件（通常为 `.pt`）可用于评估和推理，无法恢复优化器状态。更换商品目录或切分后，重新准备并训练下游模型。
- 输出目录通常须为空或不存在。Shell 的 `>` 会覆盖同名报告，重跑时请更换报告名。

## 本地产物

`artifacts/` 不随仓库下载。首次运行时，完成[环境准备](#环境准备)后即可按模块指南逐步执行，命令会创建所需目录。也可以直接运行全量脚本，一次生成所有模块的模拟数据、模型、评估报告和推理示例。两种方式使用相同的路径。

```bash
bash scripts/generate_artifacts.sh
```

**重复运行**时，为要重跑的步骤指定新的输出目录或文件名，并同步修改后续命令的输入路径。已有配套数据可以直接复用。全量脚本要求 `artifacts/` 不存在，重跑前先将该目录移到其他位置。

各模块的实验指南列出实际路径。MTGR 教师保存在 `artifacts/mtgr/teacher/`，DIN 基线与蒸馏模型共用 `artifacts/din/`。

先在对应准备目录查看 `meta.txt` 和少量样本，再到模型目录查看 `summary.json`。逐轮记录通常在 `history.jsonl`，RQ-KMeans 用 `history.json` 记录逐层拟合，HSTU 召回把逐轮记录放在 `summary.json` 的 `history` 中。最后看评估报告或预测结果。`.pt` 是供代码加载的二进制文件。短轮次合成实验只用于验证流程。

## 离线任务失败时

先看异常末行的字段名、路径或形状，再定位失败步骤。可单独执行[样本检查](common/README.md#离线样本检查)或 [HSTU 批次诊断](hstu/guide.md#可选的批次诊断)。修复输入后从失败步骤重跑，若有残留产物请换新输出目录。

## 阅读源码与扩展

从模块 README 的「代码组织」定位文件。要跟踪一个批次，可沿 [OneRec 样本与训练流程](onerec/guide.md#从哪里读训练代码) 阅读，或从 [MTGR 窗口组批](mtgr/data/dataset.py) 跟到[单轮训练](mtgr/epoch.py)和[成熟标签损失](common/ranking/losses.py)。

开发时运行 `python3 -m mypy` 和 `python3 -m pytest -q`。数据协议、模型和示例产物的同步要求见[开发规范](AGENTS.md)。
