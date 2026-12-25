#!/usr/bin/env bash
# 只调用各算法的公开入口。
# 各算法复用 common.training 写入最优权重，RQ-KMeans 单独保存拟合结果。
# 切分名称遵循 common.samples.Split，MTGR/DIN 特征遵循 mtgr.schema；协议调整后须重跑。
# 任一离线步骤失败就停止，保留 Python 原始异常栈，避免下游读取不完整的产物。
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e artifacts ]]; then
  echo '生成失败：artifacts 已存在，请先将旧目录移走，再重新运行。' >&2
  exit 1
fi
mkdir -p artifacts

echo '正在生成：rqvae'
python3 -m rqvae.data.prepare --output-dir artifacts/rqvae/data --n-items 320
python3 -m common.sample_checks artifacts/rqvae/data
python3 -m rqvae.train \
  --train-file artifacts/rqvae/data/train.txt \
  --validation-file artifacts/rqvae/data/validation.txt \
  --output-dir artifacts/rqvae/model --epochs 3
python3 -m rqvae.export --checkpoint artifacts/rqvae/model/best.pt --data artifacts/rqvae/data/items.txt --output-dir artifacts/rqvae/output
python3 -m rqvae.evaluate --checkpoint artifacts/rqvae/model/best.pt --test-file artifacts/rqvae/data/test.txt > artifacts/rqvae/output/evaluation.json

echo '正在生成：rqkmeans'
python3 -m rqkmeans.data.prepare --output-dir artifacts/rqkmeans/data --n-items 320
python3 -m common.sample_checks artifacts/rqkmeans/data
python3 -m rqkmeans.train \
  --train-file artifacts/rqkmeans/data/train.txt \
  --output-dir artifacts/rqkmeans/model --codebook-size 4 --iterations 5
python3 -m rqkmeans.export --checkpoint artifacts/rqkmeans/model/model.pt --data artifacts/rqkmeans/data/items.txt --output-dir artifacts/rqkmeans/output
python3 -m rqkmeans.evaluate --checkpoint artifacts/rqkmeans/model/model.pt --validation-file artifacts/rqkmeans/data/validation.txt --test-file artifacts/rqkmeans/data/test.txt > artifacts/rqkmeans/output/evaluation.json

echo '正在生成：tiger'
python3 -m tiger.data.prepare --catalog artifacts/rqvae/output/catalog.json --items artifacts/rqvae/data/items.txt --output-dir artifacts/tiger/data --n-users 8 --min-length 5 --max-length 7
python3 -m common.sample_checks artifacts/tiger/data
python3 -m tiger.train \
  --train-file artifacts/tiger/data/train.txt \
  --validation-file artifacts/tiger/data/validation.txt \
  --catalog artifacts/tiger/data/catalog.json \
  --output-dir artifacts/tiger/model --epochs 2 --d-model 16 --nhead 2 --num-layers 1 --dim-feedforward 32 --beam-width 10
mkdir -p artifacts/tiger/output
python3 -m tiger.export --checkpoint artifacts/tiger/model/best.pt --catalog artifacts/tiger/model/catalog.json --history 0 1 2 --top-k 5 --beam-width 10 > artifacts/tiger/output/recommendations.json
python3 -m tiger.evaluate --checkpoint artifacts/tiger/model/best.pt --catalog artifacts/tiger/model/catalog.json \
  --test-file artifacts/tiger/data/test.txt > artifacts/tiger/output/evaluation.json

echo '正在生成：onerec'
one=artifacts/onerec
data="$one/shared/data"
# V1 和 V2 共用固定切分和监督训练循环。准备时编码 SID，训练和推理统一组装 FeatureBatch。
python3 -m onerec.data.prepare --catalog artifacts/rqkmeans/output/catalog.json --items artifacts/rqkmeans/data/items.txt --output-dir "$data"
python3 -m common.sample_checks "$data"
python3 - "$data" <<'CHECK_INPUTS'
import sys
from pathlib import Path
from common.json_io import read_lines
from common.samples import INPUT_CONFIG, Split
from onerec.data.dataset import input_fingerprint, load_encoded
from onerec.data.schema import REQUESTS_FILE, REWARD_FILE, TIGER_FILE
from semantic_ids.catalog import Catalog

data = Path(sys.argv[1])
config, = read_lines(data / INPUT_CONFIG)
signature = input_fingerprint(config, Catalog.load(data / 'catalog.json').fingerprint)
files = [f'{split}.txt' for split in Split.ALL]
for name in [*files, REWARD_FILE, REQUESTS_FILE, TIGER_FILE]:
    load_encoded(data / name, signature)
CHECK_INPUTS
python3 -m onerec.v1.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --output-dir "$one/v1/dense"
python3 -m onerec.v1.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --output-dir "$one/v1/moe" --experts 4 --top-k 2
echo '正在训练：OneRec V1 逐视频打分，按列表均值拟合会话奖励'
python3 -m onerec.v1.reward.train \
  --train-file "$data/reward_train.txt" \
  --validation-file "$data/validation.txt" \
  --output-dir "$one/v1/reward"
python3 -m onerec.v1.reward.evaluate \
  --test-file "$data/test.txt" \
  --catalog "$data/catalog.json" \
  --checkpoint "$one/v1/reward/best.pt" > "$one/v1/reward/evaluation.json"
python3 -m onerec.v1.alignment.train \
  --train-file "$data/train.txt" \
  --exposures-file "$data/requests_train.txt" \
  --validation-file "$data/validation.txt" \
  --catalog "$data/catalog.json" \
  --checkpoint "$one/v1/moe/best.pt" --reward "$one/v1/reward/best.pt" \
  --dpo-weight 1.0 --output-dir "$one/v1/alignment"
python3 -m onerec.v2.train --num-layers 2 --experts 4 --top-k 2 \
  --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
  --output-dir "$one/v2/sft"
python3 -m onerec.v2.alignment.train --checkpoint "$one/v2/sft/best.pt" \
  --validation-file "$data/validation.txt" \
  --train-file "$data/exposures.jsonl" \
  --catalog "$data/catalog.json" \
  --output-dir "$one/v2/alignment"
# 可选诊断：核对 GBPO 所用的逐视频优势。
python3 -m onerec.v2.reward.evaluate --train-file "$data/exposures.jsonl" \
  --catalog "$data/catalog.json" \
  --output-dir "$one/v2/reward"
variants=(v1/dense v1/moe v1/alignment v2/sft v2/alignment)
for variant in "${variants[@]}"; do
  python3 -m onerec.eval.evaluate \
    --test-file "$data/test.txt" \
    --catalog "$data/catalog.json" \
    --items "$data/items.txt" \
    --checkpoint "$one/$variant/best.pt" > "$one/$variant/evaluation.json"
  python3 -m onerec.eval.export --catalog "$data/catalog.json" --checkpoint "$one/$variant/best.pt" --request "$data/request.txt" > "$one/$variant/recommendations.json"
done
python3 -m onerec.eval.benchmark \
  --train-file "$data/tiger_train.txt" \
  --validation-file "$data/validation.txt" \
  --test-file "$data/test.txt" \
  --catalog "$data/catalog.json" \
  --items "$data/items.txt" \
  --dense "$one/v1/dense/best.pt" --moe "$one/v1/moe/best.pt" --alignment "$one/v1/alignment/best.pt" \
  --v2 "$one/v2/sft/best.pt" --gbpo "$one/v2/alignment/best.pt" \
  --output-dir "$one/output"

# 原始日志写入各模块 CLI 约定的目录，准备命令共用四个文件的默认路径。
echo '正在生成：hstu/data'
python3 -m hstu.data.synthetic --output-dir artifacts/hstu/shared/events --n-users 8 --n-items 32 --days 40

# 排序与 MTGR 的 history.jsonl 均记录按整轮成熟标签数汇总的各任务 BCE。
echo '正在生成：hstu/ranking'
python3 -m hstu.ranking.data.prepare --output-dir artifacts/hstu/ranking/data
python3 -m common.sample_checks artifacts/hstu/ranking/data
python3 -m hstu.ranking.train \
  --train-file artifacts/hstu/ranking/data/train.txt \
  --validation-file artifacts/hstu/ranking/data/validation.txt \
  --output-dir artifacts/hstu/ranking/model --epochs 3
mkdir -p artifacts/hstu/ranking/output
python3 -m hstu.ranking.export --checkpoint artifacts/hstu/ranking/model/best.pt --request examples/hstu/ranking/request.txt > artifacts/hstu/ranking/output/scores.json
python3 -m hstu.ranking.evaluate --checkpoint artifacts/hstu/ranking/model/best.pt \
  --test-file artifacts/hstu/ranking/data/test.txt > artifacts/hstu/ranking/output/evaluation.json

echo '正在生成：hstu/retrieval'
python3 -m hstu.retrieval.data.prepare --output-dir artifacts/hstu/retrieval/data
python3 -m common.sample_checks artifacts/hstu/retrieval/data
python3 -m hstu.retrieval.train \
  --train-file artifacts/hstu/retrieval/data/train.txt \
  --validation-file artifacts/hstu/retrieval/data/validation.txt \
  --output-dir artifacts/hstu/retrieval/model --epochs 3
python3 -m hstu.retrieval.export --checkpoint artifacts/hstu/retrieval/model/best.pt --requests examples/hstu/retrieval/user_snapshots.txt --output-dir artifacts/hstu/retrieval/output
python3 -m hstu.retrieval.evaluate --checkpoint artifacts/hstu/retrieval/model/best.pt --test-file artifacts/hstu/retrieval/data/test.txt > artifacts/hstu/retrieval/output/evaluation.json

# MTGR、DIN 和蒸馏共用窗口数据，准备时完成组窗和特征编码，模型直接消费批次。
echo '正在生成：mtgr'
python3 -m mtgr.data.synthetic --output-dir artifacts/mtgr/events --n-users 8 --n-items 32 --days 20
python3 -m mtgr.data.prepare --output-dir artifacts/mtgr/data
python3 -m common.sample_checks artifacts/mtgr/data
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --output-dir artifacts/mtgr/model --epochs 3 --d-model 16 --nhead 2 --num-layers 2
mkdir -p artifacts/mtgr/output
python3 -m mtgr.evaluate --checkpoint artifacts/mtgr/model/best.pt \
  --test-file artifacts/mtgr/data/test.txt > artifacts/mtgr/output/evaluation.json
python3 -m mtgr.export --checkpoint artifacts/mtgr/model/best.pt --request examples/mtgr/request.txt > artifacts/mtgr/output/scores.json

echo '正在生成：multitask'
python3 -m multitask.data.prepare --output-dir artifacts/multitask/data --mode mixed --n-samples 1000
python3 -m common.sample_checks artifacts/multitask/data
for method in equal uwl dwa gradnorm pcgrad mgda; do
  python3 -m multitask.train \
    --train-file artifacts/multitask/data/train.txt \
    --validation-file artifacts/multitask/data/validation.txt \
    --output-dir artifacts/multitask/$method --method "$method" --epochs 10
  python3 -m multitask.evaluate --checkpoint artifacts/multitask/$method/best.pt --test-file artifacts/multitask/data/test.txt > artifacts/multitask/$method/evaluation.json
done
python3 -m multitask.export --checkpoint artifacts/multitask/pcgrad/best.pt --source artifacts/multitask/data/test.txt --output artifacts/multitask/predictions.txt

echo '正在生成：distillation'
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --output-dir artifacts/mtgr/teacher --epochs 3
# DIN 基线按任务累计成熟标签数量和训练损失，蒸馏另记录教师损失。
python3 -m din.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --output-dir artifacts/din/baseline --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/logit --method logit --temperature 2 --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/mse --method feature --feature-metric mse --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/cosine --method feature --feature-metric cosine --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/relation --method relation --temperature 1 --epochs 3

# 基线及蒸馏模型都重载评估并导出，便于对照阅读。
for method in baseline logit mse cosine relation; do
  mkdir -p "artifacts/din/$method/output"
  python3 -m din.evaluate --checkpoint "artifacts/din/$method/best.pt" \
    --timings "artifacts/din/$method/output/timings.json" --test-file artifacts/mtgr/data/test.txt > "artifacts/din/$method/output/evaluation.json"
  python3 -m din.export --checkpoint "artifacts/din/$method/best.pt" --request examples/mtgr/request.txt > "artifacts/din/$method/output/scores.json"
done
# 对照单商品和整组推荐的字段定义，检查实际导出结果。
python3 - "${variants[@]}" <<'CHECK'
import sys
import json
from pathlib import Path

from common.json_io import read_lines
from common.runtime import load_checkpoint
from common.ranking import ACTIONS
from onerec.data.schema import Recommendation
from onerec.training.metrics import EpochMetrics
from tiger.data.schema import Prediction

history = read_lines(Path('artifacts/din/baseline/history.jsonl'))
if not history or any(not (len(row['training_loss']) == len(row['valid_counts']) == len(ACTIONS))
                      for row in history):
    raise ValueError('DIN 基线缺少训练记录或任务损失与成熟标签计数未对齐')

for variant in ('v1/dense', 'v1/moe', 'v2/sft'):
    history = Path('artifacts/onerec') / variant / 'history.jsonl'
    records = read_lines(history)
    if not records or any(set(row[phase]) != EpochMetrics.__required_keys__
                          for row in records for phase in ('training', 'validation')):
        raise ValueError(f'{history} 缺少训练记录或指标字段不符合定义')

expected, = read_lines(Path('artifacts/mtgr/data/config.txt'))
for root in ('mtgr', 'din'):
    for path in (Path('artifacts') / root).glob('*/best.pt'):
        if load_checkpoint(path)['input_config'] != expected:
            raise ValueError(f'{path} 与共享输入配置不一致')

for path, schema in [
    (Path('artifacts/tiger/output/recommendations.json'), Prediction),
    *((Path('artifacts/onerec') / variant / 'recommendations.json', Recommendation) for variant in sys.argv[1:]),
]:
    result = json.loads(path.read_text(encoding='utf-8'))
    if schema is Recommendation and not result['history']:
        raise ValueError(f'{path} 缺少从请求曝光中提取的商品历史')
    rows = result if schema is Prediction else result['recommendations']
    if not rows or any(set(row) != schema.__required_keys__ for row in rows):
        raise ValueError(f'{path} 的推荐字段与 {schema.__name__} 不一致')
CHECK
printf '全部产物生成完成。阅读入口见 README.md 的本地产物章节。\n'
