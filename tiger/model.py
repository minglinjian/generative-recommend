"""单商品 SID 生成与逐码位交叉熵损失。"""
from torch import Tensor, nn
from torch.nn import functional as F

from generation.transformer import decode_tokens, embed_tokens, transformer_config
from semantic_ids.vocabulary import Vocabulary


class GenerativeRecommender(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        sid_length: int,
        max_history: int = 20,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = transformer_config(vocab_size, sid_length, max_history, d_model, nhead,
                                         num_layers, dim_feedforward, dropout)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.pad)
        self.dropout = nn.Dropout(dropout)
        # 历史按码字展开，目标还需预测结束标记。
        self.source_positions = nn.Embedding(max_history * sid_length, d_model)
        self.target_positions = nn.Embedding(sid_length + 1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        # 禁用 nested tensor，使训练/推理及不同 padding 布局使用同一计算路径。
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """将历史 [B,S] 编码为 [B,S,D] 和布尔掩码 [B,S]，True 表示补齐。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        """
        embedded = embed_tokens(source, self.embedding, self.source_positions, self.dropout)
        padding = source.eq(Vocabulary.pad)
        return self.encoder(embedded, src_key_padding_mask=padding), padding

    def decode(self, decoder_input: Tensor, memory: Tensor, source_padding: Tensor) -> Tensor:
        x = embed_tokens(decoder_input, self.embedding, self.target_positions, self.dropout)
        hidden = decode_tokens(self.decoder, x, decoder_input, memory, source_padding)
        return self.output(hidden)

    def forward(self, source: Tensor, decoder_input: Tensor) -> Tensor:
        """根据历史和右移目标 [B,T]，输出词表分数 [B,T,V]。

        :param source: 任务定义的历史输入。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        """
        memory, padding = self.encode(source)
        return self.decode(decoder_input, memory, padding)

    def loss(self, source: Tensor, decoder_input: Tensor, targets: Tensor) -> Tensor:
        """计算解码目标的平均交叉熵，忽略补齐位置，保留结束标记的监督。

        :param source: 历史商品展开并补齐后的 token [B,S]。
        :param decoder_input: 右移后的解码 token [B,T]，每行从起始标记开始。
        :param targets: 与解码输入对齐的监督 token [B,T]，补齐位置不计损失。
        """
        logits = self(source, decoder_input)
        # 合并批次和时间轴，保留词表轴，让每个有效码位各贡献一次交叉熵。
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=Vocabulary.pad)
