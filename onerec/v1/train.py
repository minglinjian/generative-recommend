"""OneRec V1 监督训练入口。"""
from onerec.training.cli import supervised_parser
from onerec.training.supervised import train

from .model import OneRecV1


def main() -> None:
    parser = supervised_parser('监督训练 OneRec V1')
    parser.add_argument('--balance-weight', type=float, default=0.01, help='V1 专家负载均衡损失权重')
    train(parser.parse_args(), OneRecV1)


if __name__ == '__main__':
    main()
