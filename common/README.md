# 公共数据与运行工具

[返回项目入口](../README.md)

本模块提供算法间已复用的文件读写、固定样本存储、动态历史切片、商品预处理和运行工具。它不是需要单独训练的推荐算法；跑通某个模型时，直接使用对应模块入口即可。

## 功能入口

| 文件 | 职责 |
|---|---|
| [cli.py](cli.py) | 实验产物路径、切分文件参数和中文命令行帮助 |
| [json_io.py](json_io.py) | JSON Lines 读写、内容指纹；读入报错包含行号，写入拒绝覆盖 |
| [validation.py](validation.py) | 整数等基本校验；不把 bool 视作合法整数配置 |
| [samples.py](samples.py) | 三路固定样本、清单与指纹 |
| [sequences.py](sequences.py) | 每用户完整序列、目标引用、动态切片和调试导出 |
| [training.py](training.py) | 训练参数、独立洗牌的批次加载器、逐轮记录与最优权重写入 |
| [runtime.py](runtime.py) | 输出目录保护、设备选择、模型加载与临时评估模式 |
| [items/](items/) | RQ-VAE、RQ-KMeans、TIGER 和 OneRec 复用的商品特征读写及预处理 |

## 数据存储与动态序列协议

切分名称统一使用 `common.samples` 中的 `Split.TRAIN`、`Split.VALIDATION`、`Split.TEST`，遍历全部切分使用 `Split.ALL`。准备、加载、训练及评估共同复用这些定义，落盘名称仍为 `train`、`validation`、`test`。

序列任务从 `--sequences-file` 所在目录读取清单，非序列任务从 `--train-file` 所在目录读取。加载器只读取指定的切分。调用 Python 接口时，省略 `split_files` 会读取目录下的全部切分。

| 入口 | 切分文件与默认路径 |
|---|---|
| RQ-VAE、RQ-KMeans、多任务、TIGER、HSTU、MTGR、DIN 和蒸馏训练 | 接受 `--train-file`、`--validation-file`、`--test-file`。省略的参数使用各自的默认路径，更换准备目录时请一起指定 |
| OneRec 监督训练、奖励训练和偏好对齐 | 只读取训练和验证文件。独立评估指定测试文件，对照实验接受三份文件 |
| TIGER 和 HSTU 排序独立评估 | 只读取 `--split` 选中的切分，未指定路径时从序列所在目录读取 |

### 离线样本检查

各任务的 `data.prepare` 负责构造样本和检查任务规则，例如目标时间与反馈成熟度。已有符合协议的数据可直接交给模型，数据质量由提供方保证。训练和评估不会重算各切分文件的内容指纹，因此文件被修改或切分放错时可能不会报错。

[独立检查命令](sample_checks.py)核对三份切分的数量、内容指纹，以及序列任务的用户和历史引用边界。示例生成脚本会在各任务准备完成后执行该命令。也可以单独运行，例如检查 TIGER 样本。

```bash
python3 -m common.sample_checks artifacts/tiger/data
```

训练记录中的清单指纹用于追溯样本来源。生成示例时，脚本单独核对 MTGR 和 DIN 的共享清单。推理按调用方提供的时间窗口和历史直接计算，权重加载时只核对模型与映射的兼容性。

每个准备目录包含以下文件。

```text
train.txt          训练商品、向量样本或目标引用
validation.txt     验证商品、向量样本或目标引用
test.txt           测试商品、向量样本或目标引用
meta.txt           一行清单：任务、版本、准备参数、样本数量和各切分内容指纹
```

TXT 使用 UTF-8 JSON Lines：**每行一个完整 JSON 对象**，不加空行或注释。模型权重保存为 `.pt` 文件，评估报告使用 JSON 格式。

### 序列任务怎样还原历史

[各任务的数据协议](../README.md#模块导航)分别说明每行字段和切分规则。这里用 TIGER 说明序列加载器怎样把两个文件关联起来。

| 文件 | 示例行 | 读取方式 |
|---|---|---|
| `sequences.txt` | `{"user_id":7,"sequence":[10,20,30,40,50]}` | 每个用户的完整序列只存一次 |
| `train.txt` | `{"user_id":7,"position":2,"history_end":2,"target":30}` | 按 `user_id` 找到序列，取下标 2 的商品作为目标 |

`history_end` 是历史右侧的开区间边界。上例在 `max_history=1` 时读取 `sequence[1:2]`，模型只看到商品 20。目标和后续商品都不会进入这段历史。TIGER 和 OneRec 的序列存商品 ID，HSTU 和 MTGR 的序列存带时间的事件。只有目标指向单个序列位置的任务才需要 `position`，它和 `history_end` 的区别见[召回样本的时间边界](../hstu/data/schema.md#召回样本)。

**准备阶段固定序列、目标位置和数据集归属；加载阶段动态截取历史、编码和组装 batch。** TIGER、OneRec 监督训练和奖励训练的 `--max-history` 按商品数计，HSTU 按事件数计，MTGR 与 DIN 基线只截取窗口开始前的静态历史，窗口内实时事件完整保留。以上入口默认长度均为 20。蒸馏沿用教师配置，OneRec 对齐分别沿用生成模型和奖励模型的长度，对照实验要求三个列表模型的长度一致。独立评估与推理沿用各自的 checkpoint。改变长度需训练新的模型。

改数据集归属、原始序列或观察窗口时必须重新准备新目录；调整历史长度无需重新准备。拟合标准化参数属于训练，且只用训练集。按轮训练时使用验证集选模，测试集不参与梯度更新或选模。各任务的窗口与序列语义不同，不能直接混合指标比较。

## 动态样本调试

以下 Python 示例在项目根目录执行，前提是已按 [HSTU 向量生成流程](../hstu/retrieval/guide.md#最小完整示例) 准备好对应目录。

`common.sequences.slice_history(sequence, history_end, max_history)` 是纯切片函数；`build_sample(reference, sequences, max_history)` 返回含 history 的可读样本。训练 Dataset 和调试导出共用这套规则。

以下示例按召回模型默认的历史长度展开第一条训练样本。

```python
from common.samples import Split
from hstu.retrieval.data.dataset import load_data

datasets, index, manifest = load_data("artifacts/hstu/retrieval/data", max_history=20)
print(datasets[Split.TRAIN].examples[0])
```

排序将导入换成 `hstu.ranking.data.dataset.load_data`；TIGER 换成 `tiger.data.dataset.load_data`，并将数据目录换成对应模块的准备目录。需要写入文件时，调用 `common.sequences.export_samples`，传入 `.examples` 和输出路径。`limit` 省略时导出整个切分，目标文件必须不存在。调试文件包含展开历史，仅供检查，不能作为训练准备目录。

Dataset 不预先缓存所有历史张量，但当前仍一次读入完整序列与目标索引。超大数据需进一步使用分片或按需磁盘读取。

MTGR 的 Dataset 返回用户窗口 Token 批次，不提供上述候选/单目标 `.examples` 接口；其窗口语义见 [MTGR 文档](../mtgr/README.md)。多任务模块使用固定向量样本，不涉及动态历史。

## 使用边界

准备数据的 TXT 是 UTF-8 JSON Lines，文件扩展名不能用来判断是否为原始日志或训练样本；须依据模块协议。指纹是内容摘要，用于发现数据被改动或模型/目录误配，不代替业务字段校验。改变原始数据、切分或观察窗口应重新准备新目录，不手动修改清单以绕过检查。
