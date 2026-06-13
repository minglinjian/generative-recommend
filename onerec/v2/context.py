"""将画像和长短期行为一次映射为各解码层共用的键值。"""
from torch import Tensor, nn


class ContextProcessor(nn.Module):
    def __init__(self, width: int, kv_width: int) -> None:
        super().__init__()
        self.projection = nn.Linear(width, kv_width, bias=False)
        self.scale = nn.Parameter(self.projection.weight.new_ones(kv_width))

    def forward(self, tokens: Tensor) -> Tensor:
        # 显式计算 RMSNorm，兼容未提供 nn.RMSNorm 的 PyTorch 版本。
        kv = self.projection(tokens)
        return kv * (kv.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * self.scale
