# HSTU 向量生成实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](../data/schema.md#召回样本)

先完成[环境准备](../../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有向量产物时，下面的命令取第一个用户快照，用点积列出最相似的五件商品。打印的是外部商品 ID，行号只用于查表。

```bash
python3 - <<'PY'
import json
from pathlib import Path
import torch

folder = Path('artifacts/hstu/retrieval/output')
vectors = torch.load(folder / 'vectors.pt', map_location='cpu', weights_only=True)
ids = json.loads((folder / 'metadata.json').read_text())['item_ids']
scores = vectors['item_vectors'] @ vectors['user_vectors'][0]
print([ids[i] for i in scores.topk(min(5, len(ids))).indices.tolist()])
PY
```

## 最小完整示例

先按 [HSTU 指南](../guide.md#最小完整示例) 生成共享日志。已有 `artifacts/hstu/shared/events/` 时直接复用。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 固定下一次点击目标

```bash
python3 -m hstu.retrieval.data.prepare \
  --items artifacts/hstu/shared/events/items.txt \
  --requests artifacts/hstu/shared/events/requests.txt \
  --feedback artifacts/hstu/shared/events/feedback.txt \
  --meta-file artifacts/hstu/shared/events/meta.txt \
  --output-dir artifacts/hstu/retrieval/data
```

检查 `data/train.txt` 的点击时间和历史截止位置。每个切分都需要有点击记录。

### 2. 用全库商品预测下一次点击

例如，用户先收藏 A、再点击 B。以这次点击为目标时，收藏 A 可以进入历史，这次点击 B 只能作标签。模型读取点击前的多行为历史，计算用户向量与全库商品向量的点积，再除以温度得到分类分数。[训练程序](epoch.py)用交叉熵提高目标商品的预测概率，用户编码器和商品向量在同一轮训练中更新。

```bash
python3 -m hstu.retrieval.train \
  --train-file artifacts/hstu/retrieval/data/train.txt \
  --validation-file artifacts/hstu/retrieval/data/validation.txt \
  --test-file artifacts/hstu/retrieval/data/test.txt \
  --sequences-file artifacts/hstu/retrieval/data/sequences.txt \
  --output-dir artifacts/hstu/retrieval/model --max-history 20 --epochs 3
```

在 `model/summary.json` 的 `history` 中找出验证集 `cross_entropy` 最低的一轮，核对 `best_epoch`。程序重载这一轮的权重，最终结果写入 `test`。本模块的 `evaluate.py` 是训练内部评估函数，没有独立评估 CLI，不要套用排序模块的评估命令。MRR 是目标排名倒数的平均值，越高表示目标通常越靠前。

### 3. 导出用户和商品向量

```bash
python3 -m hstu.retrieval.export --checkpoint artifacts/hstu/retrieval/model/best.pt \
  --requests examples/hstu/retrieval/user_snapshots.txt \
  --output-dir artifacts/hstu/retrieval/output
```

训练输出 `best.pt` 和 `summary.json`。导出输出 `vectors.pt`，包含 `user_vectors`、`item_vectors` 两个 CPU 张量；`metadata.json` 给出对应行的用户快照与商品 ID、模型文件 SHA-256、商品映射指纹、维度和归一化约定。商品向量排除 padding。二者来自同一 checkpoint，点积除以 temperature 即训练 logits；向量本身不携带温度。

确认导出目录生成 `vectors.pt` 与 `metadata.json`，检查元信息中的用户/商品数与维度。真实日志按[共享数据协议](../data/schema.md#导入自己的日志) 提供，推理快照需替换为对应商品库的 ID；见[输入示例](../../examples/hstu/README.md)。

### 4. 从向量得到候选商品

回到[快速体验](#快速体验)运行点积示例。先按分数取前五个行号，再用同一次导出的 `metadata.json` 查回商品 ID。温度为正，对同一用户的所有分数除以它不会改变顺序。

## 换一组用户快照

用户快照文件为一行一个 JSON 对象，例如：

```json
{"user_id": 1, "timestamp": 1700000100, "history": [{"item_id": 3, "action": "click", "timestamp": 1700000000}]}
```

历史按时间排序且严格早于 timestamp；商品必须属于训练目录。允许空历史；相同用户不同截止时间可导出多个向量。请求文件由调用方提供。编码仅保留最近 `max_history` 个事件；由调用方按截止时间筛选历史，模型只读取历史事件。因此同一历史在不同截止时间的向量相同。

## 调整历史长度

`--max-history` 默认取最近 20 条事件。要改变历史长度，复用准备数据，在第 2 步设置新长度并重新训练，第 3 步改用新的权重和输出目录。更多选项见 `python3 -m hstu.retrieval.train --help`。

要核对训练时可见的事件，按[动态样本调试](../../common/README.md#动态样本调试)查看样本，把示例的 `max_history` 改为当前模型的值。

当前完整序列和目标引用仍驻留内存，历史张量按需生成。
