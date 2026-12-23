# SID 生成共享组件

[TIGER](../tiger/README.md) 和 [OneRec](../onerec/README.md) 依赖本目录。这里没有训练入口，样本、损失、商品边界和最终排名由算法模块管理。

- [SIDTransformer](transformer.py) 通过 `encode()` 接收任务定义的历史输入。TIGER 使用商品历史张量，OneRec 使用 `FeatureBatch`。两者共用右移后的解码输入。默认目标位置容量为 SID 长度加一，列表模型通过 `target_length` 指定容量。编码结果和历史补齐掩码在搜索过程中复用。
- [expand_beams](beam_search.py) 每次扩展一个 Token。每条路径携带包含起始标记的完整输入和累计对数概率，同批前缀必须等长。按用户归属复用编码结果，先在全词表计算对数概率，再调用 `allowed(owner, prefix)` 过滤，按用户分别截断。同分时按 Token 序列升序。
- [PrefixTree](../semantic_ids/prefix_tree.py) 由 SID 目录生成。TIGER 自行处理 EOS，OneRec 自行处理列表去重、商品边界和历史过滤。新增算法可独立选择这些组件，无需给公共层增加算法名判断。

## 代码组织

```text
generation/
├── transformer.py   # 语义 ID 序列的编码器与解码器
└── beam_search.py   # 按用户批量执行束搜索
```
