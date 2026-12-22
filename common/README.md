# 公共数据与运行工具

[返回项目入口](../README.md)

本模块提供算法间已复用的文件读写、固定样本存储、离线历史切片、商品预处理和运行工具。它不是需要单独训练的推荐算法；跑通某个模型时，直接使用对应模块入口即可。

## 功能入口

| 文件 | 职责 |
|---|---|
| [cli.py](cli.py) | 实验产物路径、切分文件参数和中文命令行帮助 |
| [json_io.py](json_io.py) | JSON Lines 读写、内容指纹；读入报错包含行号，写入拒绝覆盖 |
| [validation.py](validation.py) | 整数等基本校验；不把 bool 视作合法整数配置 |
| [samples.py](samples.py) | 三路固定样本、清单与指纹 |
| [sequences.py](sequences.py) | 离线历史切片及历史长度设置 |
| [training.py](training.py) | 训练参数、独立洗牌的批次加载器、逐轮记录与最优权重写入 |
| [runtime.py](runtime.py) | 输出目录保护、设备选择、模型加载与临时评估模式 |
| [items/](items/) | RQ-VAE、RQ-KMeans、TIGER 和 OneRec 复用的商品特征读写及预处理 |

## 数据存储与样本协议

切分名称统一使用 `common.samples` 中的 `Split.TRAIN`、`Split.VALIDATION`、`Split.TEST`，遍历全部切分使用 `Split.ALL`。准备、加载、训练及评估共同复用这些定义，落盘名称仍为 `train`、`validation`、`test`。

`prepare` 负责特征处理、ID 编码、历史截取、标签构造、筛选和切分。标准化参数及基线统计只在训练集上拟合。训练读取已编码的样本，转为张量、组批和补齐，然后执行前向计算、损失计算、反向传播和权重保存。

| 入口 | 读取的文件 |
|---|---|
| 常规训练 | `--train-file`、`--validation-file` 和训练文件所在目录的 `config.txt`。TIGER 验证生成时还要 `--catalog` |
| RQ-KMeans | 只拟合训练样本，读取训练文件和标准化配置 |
| OneRec | 监督训练用 `train.txt`，奖励模型用 `reward_train.txt`。偏好对齐的动态候选和模拟曝光见 [OneRec 指南](../onerec/guide.md) |
| 独立评估 | 指定权重和 `--test-file`。TIGER 和 HSTU 排序也可选择验证集，RQ-KMeans 同时报告验证和测试结果 |

### 离线样本检查

各任务的 `data.prepare` 负责构造样本和检查任务规则，例如目标时间与反馈成熟度。已有符合协议的数据可直接交给模型，数据质量由提供方保证。训练和评估不会重算各切分文件的内容指纹，因此文件被修改或切分放错时可能不会报错。

[独立检查命令](sample_checks.py)核对三份切分的数量和内容指纹。示例生成脚本会在各任务准备完成后执行该命令。也可以单独运行，例如检查 TIGER 样本。

```bash
python3 -m common.sample_checks artifacts/tiger/data
```

生成示例时，脚本单独核对 MTGR 和 DIN 的共享输入配置。推理按调用方提供的时间窗口和历史直接计算，权重加载时只核对模型与映射的兼容性。

每个准备目录包含以下文件。

```text
train.txt          训练样本
validation.txt     验证样本
test.txt           测试样本
config.txt         模型输入配置，如词表、历史长度或训练集统计量
meta.txt           一行清单：任务、版本、准备参数、样本数量和各切分内容指纹
```

TXT 使用 UTF-8 JSON Lines：**每行一个完整 JSON 对象**，不加空行或注释。模型权重保存为 `.pt` 文件，评估报告使用 JSON 格式。

### 历史长度和样本单位

准备程序把每条样本的可见历史和监督信号一起写入切分文件。TIGER 每行预测下一件商品，OneRec 每行包含一次会话，HSTU 排序每行对应一个候选，召回每行对应一次点击。MTGR、DIN 和蒸馏共用已编码的用户窗口，每行可含多次请求。

准备时用 `--max-history` 设定历史长度，默认 20。TIGER 和 OneRec 按商品计，HSTU 按事件计，MTGR 仅限制窗口前的静态事件。调整历史长度时请重新准备数据并更新后续输入路径。

## 查看训练样本

按 [HSTU 召回指南](../hstu/retrieval/guide.md) 准备数据后，在项目根目录读取第一条样本。

```bash
head -n 1 artifacts/hstu/retrieval/data/train.txt | python3 -m json.tool
```

`item_ids`、`actions` 和 `timestamps` 保存点击前可见的事件，`target` 是从零开始的商品类别。

## 使用边界

准备数据的 TXT 是 UTF-8 JSON Lines，文件扩展名不能用来判断是否为原始日志或训练样本；须依据模块协议。指纹是内容摘要，用于发现数据被改动或模型/目录误配，不代替业务字段校验。改变原始数据、切分或观察窗口应重新准备新目录，不手动修改清单以绕过检查。
