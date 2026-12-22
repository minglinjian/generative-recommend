# 多任务优化实验指南

[模块介绍](README.md) · [算法原理](theory.md) · [数据字段与样本构造](data/schema.md)

先完成[环境准备](../README.md#环境准备)，在项目根目录执行命令。没有本地模型或数据时，直接从[最小完整示例](#最小完整示例)开始。

## 快速体验

已有示例产物时，对比 `artifacts/multitask/equal/history.jsonl` 和 `artifacts/multitask/pcgrad/history.jsonl` 的首轮记录。先看 `shared_gradient_norms` 和 `conflict_fraction`，再读 `validation.metrics`。PCGrad 的 `weights` 为 `null` 是正常现象，它直接修改梯度方向。

## 最小完整示例

不用准备商品或用户日志。示例用同一批特征同时学习两个分类目标和一个回归目标。**三个任务在一个模型里联合训练，六种优化策略各自从头训练一个模型。** 第 2、3 步能跑完一次训练和预测。第 4 步只复用第 1 步的数据，不读取 PCGrad 权重。

示例沿用全量脚本的目录。重新实验时请使用新的输出目录，并同步修改后续命令的路径。

### 1. 生成混合任务

```bash
python3 -m multitask.data.prepare --output-dir artifacts/multitask/data --mode mixed \
  --n-samples 1000
```

打开 `artifacts/multitask/data/meta.txt`，核对 `metadata.task_types` 和[混合模式的标签顺序](data/schema.md#先确定每一列的任务)。要切换到纯分类或纯回归，改用 `--mode binary` 或 `--mode regression`，指定新的准备目录，并同步替换后续命令中的数据路径。

### 2. 用 PCGrad 处理共享参数上的梯度冲突

[每个批次](epoch.py)先分别计算三个任务的损失和它们对共享参数的梯度。若两个任务的梯度点积为负，PCGrad 会投影掉冲突分量，再合并梯度更新共享参数。日志中的 `conflict_fraction` 在投影前计算，因此它直接反映原始冲突，不能用来判断投影后还剩多少冲突。

每轮验证时，将各任务验证损失分别除以该任务训练开始前的训练集损失，再取平均。这个平均值最低的一轮保存为 `best.pt`。所有策略都用同一规则选模。

```bash
python3 -m multitask.train \
  --train-file artifacts/multitask/data/train.txt \
  --validation-file artifacts/multitask/data/validation.txt \
  --output-dir artifacts/multitask/pcgrad --method "pcgrad" --epochs 10
```

在 `artifacts/multitask/pcgrad/summary.json` 检查最佳轮次和各任务验证指标。

### 3. 导出测试样本预测

```bash
python3 -m multitask.evaluate --checkpoint artifacts/multitask/pcgrad/best.pt --test-file artifacts/multitask/data/test.txt > artifacts/multitask/pcgrad/evaluation.json
python3 -m multitask.export --checkpoint artifacts/multitask/pcgrad/best.pt \
  --source artifacts/multitask/data/test.txt \
  --output artifacts/multitask/predictions.txt
```

打开 `artifacts/multitask/predictions.txt` 对照测试样本。导出文件需使用新路径。

### 4. 可选，补齐其余五种对照

以 `equal` 等权训练为基线。想看任务权重如何变化，可比较 `uwl`（学习不确定性）、`dwa`（跟踪损失下降速度）和 `gradnorm`（平衡梯度范数）。想看共享梯度如何合并，可比较 PCGrad 和 `mgda`（寻找范数较小的梯度组合）。

```bash
for method in equal uwl dwa gradnorm mgda; do
  python3 -m multitask.train \
    --train-file artifacts/multitask/data/train.txt \
    --validation-file artifacts/multitask/data/validation.txt \
    --output-dir artifacts/multitask/$method --method "$method" --epochs 10
  python3 -m multitask.evaluate --checkpoint artifacts/multitask/$method/best.pt --test-file artifacts/multitask/data/test.txt > artifacts/multitask/$method/evaluation.json
done
```

每种策略目录下应生成 `best.pt`、`history.jsonl` 和 `summary.json`。第 3 步的 `predictions.txt` 只包含 PCGrad 的预测。先检查预测文件与各任务测试指标，再阅读策略权重和梯度诊断。分类 accuracy 是正确预测比例，回归 RMSE 是均方根误差；不同任务的数值不能直接相加或据此判定策略优劣。

## 怎样读日志

`history.jsonl` 每轮保存训练损失、验证损失与指标、应用权重的样本加权均值、原始共享梯度范数均值、原始梯度负余弦任务对比例，以及 MGDA 最大对偶间隙。零梯度对不计为冲突，但包含在任务对分母中。`best.pt` 保存模型、策略状态、配置和任务类型；目前仅支持推理加载，不提供断点续训入口。

选模时的归一化只用于比较轮次，避免尺度较大的回归损失主导选择。相同种子固定模型初始化和批次顺序，PCGrad 随机数流独立。`summary.json` 保存最佳轮次与验证报告，各策略的独立测试报告保存在 `evaluation.json`。分类报告 accuracy，回归报告 RMSE；不同任务指标不直接相加。

## 调整模拟任务

共享潜变量与任务独有特征共同生成标签。二分类使用 sigmoid 概率进行 Bernoulli 采样；回归使用连续信号加噪声。`--noise` 控制基础噪声，三个任务分别乘以 1、2、3；`--scale` 控制第三个回归任务的目标尺度；`--correlation` 是共享信号的系数，并非标签相关系数，也不保证产生指定程度的梯度冲突。多个任务都使用同一个系数，因此负值也不等价于反向任务。默认值分别为 0.3、5、0.5。建议通过训练日志观察实际冲突比例，而不预设算法效果排名。

## 验证实现

```bash
python3 -m pytest tests/test_multitask.py -q
```

测试包括 MGDA 可解析解与零梯度、PCGrad 冲突投影、DWA 历史轮次、混合 UWL 系数、共享/独立参数梯度语义、权重约束、可复现性、指纹篡改拒绝，以及全部六种方法 × 三种任务模式的准备、训练、加载与输出流程。
