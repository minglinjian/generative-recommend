# OneRec V2 奖励机制

[独立验证命令](../guide.md#可选检查奖励分布)和 GBPO 按相同顺序读取[历史曝光](../../data/exposures.py)。验证无需加载模型。

1. [奖励函数](../../reward/percentile.py)按用户和片长分桶。例如同一桶的历史观看为 5、10、25 秒，本次观看 15 秒，分位数为 2/3。空桶取 0.5。
2. [优势函数](../../training/advantages.py)比较批内分位数。严格超过上四分位数记为 +1，点踩优先记为 −1，其他为 0。改变批大小可能改变优势。

在 `artifacts/onerec/v2/reward/exposures.jsonl` 按相同下标检查视频、分位数、点踩和优势。`evaluation.json` 汇总去重用户数、视频数和正、负、中性数量。
