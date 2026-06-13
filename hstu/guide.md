# HSTU 实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](data/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有示例产物时，打开 `artifacts/hstu/ranking/output/scores.json` 看候选顺序，再打开 `artifacts/hstu/retrieval/output/metadata.json` 看向量行号与商品的对应关系。前者能直接读出排序，后者要和向量文件一起使用。

## 最小完整示例

两条路线只共享原始日志，各自准备样本、训练和选模。已有 `artifacts/hstu/shared/events` 时直接进入第 2 步。想先召回再排序时，需要自行把向量检索得到的商品 ID 组装成[排序请求](../examples/hstu/README.md)，示例脚本分别演示这两个任务。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 生成共享日志

```bash
python3 -m hstu.data.synthetic --output-dir artifacts/hstu/shared/events --n-users 8 \
  --n-items 32 --days 60
```

默认种子为 42。输出目录必须为空或不存在，生成后应包含 `items.txt`、`requests.txt`、`feedback.txt` 和 `meta.txt`。

在 `artifacts/hstu/shared/events` 查看 `requests.txt` 的第一条曝光，按 `request_id` 到 `feedback.txt` 查找后续行为。没有反馈的曝光也会保留。自有数据需符合[四文件协议](data/schema.md#原始日志协议)。

### 2. 选择训练任务

| 手头有什么 | 训练目标与切分依据 | 从哪里接着做 | 最终输出 |
|---|---|---|---|
| 已有候选，想决定展示顺序 | 按曝光时间切分，预测每件候选的点击、收藏、购买 | [排序实验](ranking/guide.md#最小完整示例) | `ranking/output/scores.json`，只排序传入的候选 |
| 只有历史，想从全库找候选 | 按点击时间切分，预测下一次点击的商品 | [向量实验](retrieval/guide.md#最小完整示例) | `retrieval/output/vectors.pt` 和 `metadata.json`，用点积查找商品 |

两条路线都从原始日志开始。请分别准备训练目录，曝光请求引用和点击目标引用不能混用。

## 可选的批次诊断

原始事件和目标引用的时间边界在数据加载时检查。模型直接使用组批结果。完成排序实验第 1 步后，修改编码器或自定义 DataLoader 时可以在项目根目录抽查排序数据的第一个批次。

```bash
python3 - <<'PYTHON'
from torch.utils.data import DataLoader
from common.samples import Split
from hstu.audit import audit_batch
from hstu.inputs import collate_examples
from hstu.ranking.data.dataset import load_data

datasets, _, _ = load_data('artifacts/hstu/ranking/data')
loader = DataLoader(datasets[Split.TRAIN], batch_size=32, collate_fn=collate_examples)
audit_batch(next(iter(loader)), ranking=True)
PYTHON
```

通过时无输出，失败时报出批次内的行号和原因。召回批次使用 `ranking=False`。排序末位是候选，真实历史须严格早于它。召回批次只有历史，目标时间边界由加载器负责。诊断会把张量转成 Python 列表，只用于排查问题。
