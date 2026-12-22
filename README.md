# 生成式推荐实践

用 PyTorch 从商品向量出发，学习怎样生成下一件商品、整组推荐，以及怎样给已有候选排序。示例使用小规模模拟数据，在 CPU 上即可运行。各模块通过文件衔接，适合离线实验。

模拟数据用于演示离线流程。使用自己的数据时，请按各模块的输入协议准备文件，并确保字段、商品 ID 和特征值正确。训练、评估和推理直接使用准备好的数据，缺失字段和未知商品等错误会在使用时抛出。需要检查样本文件时，可单独运行 [离线检查命令](common/README.md#离线样本检查)。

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

模块的 `README.md` 说明任务、输入和输出。第一次运行时，从 `guide.md` 的完整实验开始。已有[本地产物](#本地产物)时，直接看快速体验。想核对某一行数据就查 `schema.md`，想理解模型怎样使用这些数据就读 `theory.md`。

数据协议按输入来源组织，多个模型可以共用一份说明。

| 输入来源 | 数据字段与样本构造 | 哪些实验可以复用 |
|---|---|---|
| 商品向量 | [商品切分与编码目录](common/items/schema.md) | RQ-VAE 和 RQ-KMeans 可共用准备数据，各自拟合和导出目录 |
| 商品交互或视频会话 | [TIGER 单品目标](tiger/data/schema.md) · [OneRec 列表目标](onerec/data/schema.md) | 可共用商品目录，分别准备交互序列和曝光会话 |
| 曝光与反馈 | [HSTU 排序和召回](hstu/data/schema.md) | 共用原始日志，分别按曝光和点击构造目标 |
| 带类别和价格的曝光日志 | [用户窗口与候选特征](mtgr/data/schema.md) | MTGR、DIN 和蒸馏共用同一份准备数据 |
| 固定维度的特征与标签 | [多任务样本](multitask/data/schema.md) | 六种策略共用同一份切分 |

### 从函数签名读懂数据

以 OneRec 为例，从 [Session](onerec/data/schema.py) 可以查到一次曝光包含哪些视频反馈。[SessionRules](onerec/data/sessions.py) 把反馈转成 `SessionSample`，其中 `history_end` 是不包含右端点的历史截止位置。[准备入口](onerec/data/prepare.py) 写入已编码的历史、画像、行为特征、右移输入和标签。[training_batch](onerec/data/dataset.py) 将监督样本转为张量并补齐。[特征模块](onerec/features/context.py) 分别处理画像、短期曝光与长期行为，目标列表仍按 SID 右移监督。

其他任务的字段定义见 [共享类型](common/schema.py)、[TIGER](tiger/data/schema.py)、[HSTU](hstu/data/schema.py)、[MTGR 与 DIN](mtgr/schema.py) 和 [多任务](multitask/data/schema.py)。张量维度写在组批和模型方法旁，常用的 `B`、`L`、`D` 分别表示批量、序列长度和隐藏维度。

安装开发依赖后，运行 `python3 -m mypy` 检查业务代码的函数签名和字段访问。`TypedDict` 在运行时仍是普通字典，读取外部数据时仍需检查字段、取值范围和张量形状。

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

1. 先准备数据，再训练和评估或导出。准备时完成特征处理、ID 编码、历史截取、标签构造、样本筛选和切分，写出 `train.txt`、`validation.txt` 和 `test.txt`，训练直接加载[完整样本](common/README.md#数据存储与样本协议)。两个量化模块导出的目录供下游准备数据使用，HSTU 召回导出的向量供检索使用，其他推荐模型的导出命令则用具体请求生成预测。
2. 训练集学习参数，验证集按模块规则用于选模或调参，测试集只供独立评估。输入配置 `config.txt` 与样本放在一起，训练不读取离线清单 `meta.txt`。标签“成熟”指观察窗口已结束；未成熟反馈不直接作为负例。
3. `artifacts/` 保存各模块的本地产物；具体目录和结果检查方法见模块文档。模型与数据不纳入 Git，示例和文档纳入版本管理。
4. 输出目录通常必须为空或不存在；命令中的 `>` 是 shell 重定向，会覆盖同名报告，重复运行时请另选报告名。
5. 模型权重文件称为 checkpoint（通常为 `.pt`）；当前支持固定权重重载，不支持优化器断点续训。

## 本地产物

`artifacts/` 不随仓库下载。首次运行时，完成[环境准备](#环境准备)后即可按模块指南逐步执行，命令会创建所需目录。也可以直接运行全量脚本，一次生成所有模块的模拟数据、模型、评估报告和推理示例。两种方式使用相同的路径。

```bash
bash scripts/generate_artifacts.sh
```

**重复运行**时，为要重跑的步骤指定新的输出目录或文件名，并同步修改后续命令的输入路径。已有配套数据可以直接复用。全量脚本要求 `artifacts/` 不存在，重跑前先将该目录移到其他位置。

| 产物目录 | 阅读内容 |
|---|---|
| `artifacts/rqvae/`、`artifacts/rqkmeans/` | 商品向量、量化模型、SID 目录与编码指标 |
| `artifacts/tiger/` | 历史与下一商品样本、生成模型、推荐结果与评估 |
| `artifacts/onerec/` | 共享会话、V1 列表奖励与 IPA 偏好对、[V2 模拟曝光与 GBPO](onerec/v2/README.md) 及 `output/comparison.json` 对照报告 |
| `artifacts/hstu/shared/events/` | 排序与向量生成共用的模拟曝光和反馈日志 |
| `artifacts/hstu/ranking/`、`artifacts/hstu/retrieval/` | 候选级排序样本与点击召回样本、模型、评分或向量输出 |
| `artifacts/mtgr/` | 原始日志、准备数据、精排模型及输出；`teacher/` 是蒸馏教师模型 |
| `artifacts/din/` | 复用 MTGR 准备数据；`baseline/`、`logit/`、`mse/`、`cosine/`、`relation/` 保存基线与蒸馏模型，每项含评估和评分输出 |
| `artifacts/multitask/` | 混合任务模拟数据、六种优化策略模型及 PCGrad 预测示例 |

先在对应准备目录查看 `meta.txt` 和少量样本，再到模型目录查看 `summary.json`。逐轮记录通常在 `history.jsonl`，RQ-KMeans 用 `history.json` 记录逐层拟合，HSTU 召回把逐轮记录放在 `summary.json` 的 `history` 中。最后看评估报告或预测结果。`.pt` 是供代码加载的二进制文件。短轮次合成实验只用于验证流程。

后续扩展数据协议或模型时，须同步维护生成脚本，并重新生成受影响模块及其下游的产物，详见 [开发规范](AGENTS.md)。

## 离线任务失败时

命令行参数错误由 argparse 提示。数据准备、训练、评估和导出发生运行错误时，进程以非零状态退出，终端保留 Python 异常栈。先看末行的字段名、路径或张量错误，再沿调用栈定位出错步骤。修复输入后从失败的步骤重跑。若已留下部分产物，请使用新输出目录。

样本切分、历史时间、字段类型和取值由数据提供方保证。模型加载时核对商品映射，权重形状交给 PyTorch 检查。推理时请使用同一次加载得到的模型和配套配置。修改 HSTU 编码或组批逻辑后，可单独运行[批次诊断](hstu/guide.md#可选的批次诊断)。

## 阅读源码与扩展

先从各算法的 `train.py` 看实验顺序，再按问题进入对应模块。以 MTGR 为例。

| 要理解的步骤 | 阅读入口 |
|---|---|
| 曝光如何切分，窗口如何组批 | [准备数据](mtgr/data/prepare.py) → [窗口与批次](mtgr/data/dataset.py) |
| 一个批次如何更新参数 | [单轮训练](mtgr/epoch.py) → [模型](mtgr/model.py) → [成熟标签损失](hstu/ranking/losses.py) |
| 如何选模、何时测试 | [训练调度](mtgr/train.py) → [评估](mtgr/evaluate.py) |
| 日志和最优权重如何保存 | [共享训练工具](common/training.py) |
| 如何读取权重并对新请求打分 | [推理入口](mtgr/export.py) |

按轮训练的模型在 `epoch.py` 中处理批次。DIN 基线和知识蒸馏共用 [单轮训练](distillation/epoch.py)。RQ-KMeans 的迭代由 [模型的 fit 方法](rqkmeans/model.py) 管理。两种量化算法都复用 `common/items/` 加载商品数据。

原始数据适配与切分放在 `data/`，模型计算留在模型层，输出形式放在 `export.py`。仅在实际复用时抽取共享能力，不建立包含大量任务分支的统一 Trainer。新模块同时提供功能说明、最小操作示例和结果检查方法。

全量验证命令为 `python3 -m pytest -q`。开发约定见 [AGENTS.md](AGENTS.md)，当前用法以模块文档为准。
