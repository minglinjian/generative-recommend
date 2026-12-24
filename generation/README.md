# SID 生成共享组件

[TIGER](../tiger/README.md) 和 [OneRec](../onerec/README.md) 依赖本目录。这里没有训练入口，样本、损失、商品边界和最终排名由算法模块管理。

- [共享计算](transformer.py) 包括模型参数校验、词嵌入缩放、位置编码和因果掩码。TIGER 和 OneRec V1 自行组装标准编码器和解码器，通过 `decode_tokens()` 处理目标和历史补齐。OneRec V2 使用共享 KV 的解码层。
- [TIGER](../tiger/model.py) 编码商品历史，目标位置数为 `sid_length + 1`。[OneRec](../onerec/modules/base.py) 编码用户特征，目标位置数为 `session_size * (sid_length + 1) - 1`。训练时 `forward()` 依次调用 `encode()` 和 `decode()`。搜索时只编码一次，将 `model.decode` 和编码结果传给束搜索。
- [expand_beams](beam_search.py) 每次扩展一个 Token。每条路径携带包含起始标记的完整输入和累计对数概率，同批前缀必须等长。按用户归属复用编码结果，先在全词表计算对数概率，再调用 `allowed(owner, prefix)` 过滤，按用户分别截断。同分时按 Token 序列升序。
- [PrefixTree](../semantic_ids/prefix_tree.py) 由 SID 目录生成。TIGER 自行处理 EOS，OneRec 自行处理列表去重、商品边界和历史过滤。新增算法可独立选择这些组件，无需给公共层增加算法名判断。

## 代码组织

```text
generation/
├── transformer.py   # 共享嵌入计算与解码掩码
└── beam_search.py   # 按用户批量执行束搜索
```
