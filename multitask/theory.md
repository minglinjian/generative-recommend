# 多任务训练中，损失大和梯度冲突有什么区别？

[模块介绍](README.md) · [实验指南](guide.md) · [数据字段与样本构造](data/schema.md)

假设一个共享模型预测两个分类目标和一个连续值。把连续值的单位从米改成厘米，数值就放大了 100 倍。这会改变平方误差的尺度，却不能说明回归任务更重要。另一个问题是，同一参数向某个方向移动，会让分类更准，却让回归更差。

## 手算一次梯度冲突

只看两个任务在共享层上的梯度，令 A 为 (1, 0)，B 为 (−1, 1)。两者内积为 −1，说明沿一个任务的负梯度走一小步，另一个任务的损失可能上升。

- 等权相加得到 (0, 1)，第一维正好抵消。
- [PCGrad](methods/pcgrad.py) 从 A 中减去它沿 B 的冲突分量，得到 (0.5, 0.5)。新向量与原 B 内积为零。对 B 也做相应投影，再合并共享梯度。
- [MGDA](methods/mgda.py) 寻找范数最小的凸组合。这里 A 取 0.6、B 取 0.4，组合为 (0.2, 0.4)。它通过改变权重解决问题。

## 如何选择观察对象？

先用等权看基线。若任务尺度不同，观察 UWL 的学习权重。若各任务收敛快慢不同，比较 DWA 与 GradNorm。若想知道共享层的更新方向怎样变化，观察 PCGrad 和 MGDA。日志里的冲突比例来自调整前的梯度，不能据此判断投影后是否仍有冲突。

## 算法约定

| 方法 | 本实现的计算与边界 |
|---|---|
| equal | 各任务原始损失求和，权重均为 1 |
| uwl | 学习 `s=log(σ²)`；回归使用 `0.5 exp(-s) MSE + 0.5s`，二分类使用 `exp(-s) BCE + 0.5s`，后者是温度似然近似；系数不强制归一化 |
| dwa | 前两轮等权；其后使用前两轮损失比 `r`，权重为 `T softmax(r/temperature)`，任务数 `T=3`，默认温度 2 |
| gradnorm | 初始参考为首批各任务损失；在全部共享参数上计算梯度范数，以相对训练速度的 1.5 次幂设定目标；仅平衡目标更新权重，权重截为正并归一化到和为 T |
| pcgrad | 每个任务独立随机排列其他任务；负内积时向其他任务原始梯度的法平面投影，零梯度跳过；共享层取投影梯度之和，独立 head 保留自身梯度 |
| mgda | 在全部共享参数上求最小范数凸组合，权重非负且和为 1；Frank-Wolfe 精确线搜索，最多 1000 步、归一化 Gram 空间对偶间隙阈值 1e-8；独立 head 优化自身损失 |

GradNorm 使用直接正权重更新，不采用 LibMTL 的 softmax 参数化。MGDA 使用真实共享参数梯度，不是表征梯度近似 MGDA-UB；不对各任务分别做梯度归一化。求解器只对所有梯度统一缩放，保持原问题的最优权重。MGDA 可能停在帕累托驻点，有限迭代有求解误差；局部下降性质不保证有限学习率、小批量训练或测试指标逐步共同改善。PCGrad 在三个及以上任务下，后续投影可能重新引入此前的冲突。

训练使用无动量、无衰减 SGD，不裁剪梯度，便于对应实际方向；UWL/GradNorm 的策略参数由独立 Adam 更新，学习率沿用训练参数。各方法天然有不同的梯度总尺度（例如 MGDA 权重和为 1，等权为 3），相同学习率不代表相同更新幅度，不应据此宣称效果优劣。噪声、标签尺度、任务容量都会影响学习权重，UWL 权重不是纯粹的噪声估计。

## 阅读顺序与职责

- `data/prepare.py`、`data/dataset.py`：模拟、固定切分、校验与加载。
- `model.py`、`losses.py`：共享 MLP、独立 head；逐任务 BCE/MSE。
- `methods/`：每种策略一个文件，公共文件只提供梯度提取、赋值和等权协议。
- [训练调度](train.py) 负责公平初始化、验证选模和最终测试。
- [单轮训练](epoch.py) 负责策略调用、梯度诊断与参数更新。
- `evaluate.py`、`export.py`：逐任务指标和预测输出。

策略的 `backward(losses, shared_parameters, shared_gradients)` 写入模型梯度，返回本批实际使用的权重；PCGrad 返回 `None`，因为投影不能简单解释为非负任务加权。`end_epoch` 接收按样本数累计的训练损失。策略不依赖数据集与具体模型。当前接口面向 CPU、完整监督、每个任务均依赖全部共享参数的模型，尚未适配缺失标签、分布式或 AMP。

## 参考来源

实现参考 [LibMTL](https://github.com/median-research-group/LibMTL) 的算法目录和 GradNorm 说明，运行时无需安装该框架。

- [UWL：Kendall 等，CVPR 2018](https://arxiv.org/abs/1705.07115)。
- [DWA：End-to-End Multi-Task Learning with Attention，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_End-To-End_Multi-Task_Learning_With_Attention_CVPR_2019_paper.html)。
- [GradNorm：Chen 等，ICML 2018](https://proceedings.mlr.press/v80/chen18a.html)。
- [PCGrad：Gradient Surgery for Multi-Task Learning，NeurIPS 2020](https://arxiv.org/abs/2001.06782)。
- [MGDA：Multi-Task Learning as Multi-Objective Optimization，NeurIPS 2018](https://arxiv.org/abs/1810.04650)。
