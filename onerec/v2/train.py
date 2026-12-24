"""OneRec V2 监督训练入口。"""
from functools import partial

from onerec.training.cli import supervised_parser
from onerec.training.supervised import train

from .model import OneRecV2


def main() -> None:
    parser = supervised_parser('监督训练 OneRec V2')
    parser.add_argument('--kv-heads', type=int, default=1, help='V2 历史键值头数')
    parser.add_argument('--bias-step', type=float, default=0.001, help='V2 每步路由偏置调整量')
    parser.set_defaults(balance_weight=0.)
    args = parser.parse_args()
    train(args, partial(OneRecV2, kv_heads=args.kv_heads, bias_step=args.bias_step))


if __name__ == '__main__':
    main()
