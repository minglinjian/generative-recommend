#!/usr/bin/env bash
# 只调用各算法的公开入口。train 负责训练调度，epoch 由 train 调用。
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
  --test-file artifacts/rqvae/data/test.txt \
  --output-dir artifacts/rqvae/model --epochs 3
python3 -m rqvae.export --checkpoint artifacts/rqvae/model/best.pt --data artifacts/rqvae/data/items.txt --output-dir artifacts/rqvae/output

echo '正在生成：rqkmeans'
python3 -m rqkmeans.data.prepare --output-dir artifacts/rqkmeans/data --n-items 320
python3 -m common.sample_checks artifacts/rqkmeans/data
python3 -m rqkmeans.train \
  --train-file artifacts/rqkmeans/data/train.txt \
  --validation-file artifacts/rqkmeans/data/validation.txt \
  --test-file artifacts/rqkmeans/data/test.txt \
  --output-dir artifacts/rqkmeans/model --codebook-size 4 --iterations 5
python3 -m rqkmeans.export --checkpoint artifacts/rqkmeans/model/model.pt --data artifacts/rqkmeans/data/items.txt --output-dir artifacts/rqkmeans/output

echo '正在生成：tiger'
python3 -m tiger.data.prepare --catalog artifacts/rqvae/output/catalog.json --items artifacts/rqvae/data/items.txt --output-dir artifacts/tiger/data --n-users 8 --min-length 5 --max-length 7
python3 -m common.sample_checks artifacts/tiger/data
python3 -m tiger.train \
  --train-file artifacts/tiger/data/train.txt \
  --validation-file artifacts/tiger/data/validation.txt \
  --test-file artifacts/tiger/data/test.txt \
  --sequences-file artifacts/tiger/data/sequences.txt \
  --catalog artifacts/tiger/data/catalog.json \
  --output-dir artifacts/tiger/model --max-history 20 --epochs 2 --d-model 16 --nhead 2 --num-layers 1 --dim-feedforward 32 --beam-width 10
mkdir -p artifacts/tiger/output
python3 -m tiger.export --checkpoint artifacts/tiger/model/best.pt --catalog artifacts/tiger/model/catalog.json --history 0 1 2 --top-k 5 --beam-width 10 > artifacts/tiger/output/recommendations.json
python3 -m tiger.evaluate --checkpoint artifacts/tiger/model/best.pt --catalog artifacts/tiger/model/catalog.json \
  --test-file artifacts/tiger/data/test.txt \
  --sequences-file artifacts/tiger/data/sequences.txt > artifacts/tiger/output/evaluation.json

echo '正在生成：onerec'
one=artifacts/onerec
data="$one/shared/data"
# V1 和 V2 共用固定切分。V2 模拟器额外读取商品向量。
python3 -m onerec.data.prepare --catalog artifacts/rqkmeans/output/catalog.json --items artifacts/rqkmeans/data/items.txt --output-dir "$data"
python3 -m common.sample_checks "$data"
python3 -m onerec.v1.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --output-dir "$one/v1/dense"
python3 -m onerec.v1.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --output-dir "$one/v1/moe" --experts 4 --top-k 2
python3 -m onerec.v1.reward.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --output-dir "$one/v1/reward"
python3 -m onerec.v1.reward.evaluate \
  --test-file "$data/test.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --checkpoint "$one/v1/reward/best.pt" > "$one/v1/reward/evaluation.json"
python3 -m onerec.v1.alignment.train \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --checkpoint "$one/v1/moe/best.pt" --reward "$one/v1/reward/best.pt" \
  --dpo-weight 1.0 --output-dir "$one/v1/alignment"
python3 -m onerec.v2.train --num-layers 2 --experts 4 --top-k 2 \
  --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" --catalog "$data/catalog.json" \
  --output-dir "$one/v2/sft"
python3 -m onerec.v2.reward.evaluate --checkpoint "$one/v2/sft/best.pt" \
  --sequences-file "$data/sequences.txt" --catalog "$data/catalog.json" \
  --output-dir "$one/v2/reward"
python3 -m onerec.v2.alignment.train --checkpoint "$one/v2/sft/best.pt" \
  --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
  --sequences-file "$data/sequences.txt" --catalog "$data/catalog.json" \
  --output-dir "$one/v2/alignment"
# 每版复用自己的完整特征模型，只改变输入模式。
ablations=()
for mode in history profile; do
  for family in v1 v2; do
    layers=1
    variant="v1/moe_${mode}"
    if [[ "$family" == v2 ]]; then
      layers=2
      variant="v2/sft_${mode}"
    fi
    python3 -m "onerec.$family.train" --feature-mode "$mode" --experts 4 --top-k 2 --num-layers "$layers" \
      --train-file "$data/train.txt" --validation-file "$data/validation.txt" \
      --sequences-file "$data/sequences.txt" --catalog "$data/catalog.json" \
      --output-dir "$one/$variant"
    ablations+=("$variant")
  done
done
weights=()
for variant in "${ablations[@]}"; do
  weights+=("$one/$variant/best.pt")
done
for variant in v1/dense v1/moe v1/alignment v2/sft v2/alignment "${ablations[@]}"; do
  python3 -m onerec.evaluate \
    --test-file "$data/test.txt" \
    --sequences-file "$data/sequences.txt" \
    --catalog "$data/catalog.json" \
    --items "$data/items.txt" \
    --checkpoint "$one/$variant/best.pt" > "$one/$variant/evaluation.json"
  python3 -m onerec.export --catalog "$data/catalog.json" --checkpoint "$one/$variant/best.pt" --request "$data/request.txt" > "$one/$variant/recommendations.json"
done
python3 -m onerec.benchmark \
  --train-file "$data/train.txt" \
  --validation-file "$data/validation.txt" \
  --test-file "$data/test.txt" \
  --sequences-file "$data/sequences.txt" \
  --catalog "$data/catalog.json" \
  --items "$data/items.txt" \
  --dense "$one/v1/dense/best.pt" --moe "$one/v1/moe/best.pt" --alignment "$one/v1/alignment/best.pt" \
  --v2 "$one/v2/sft/best.pt" --gbpo "$one/v2/alignment/best.pt" \
  --ablation "${weights[@]}" --output-dir "$one/output"

echo '正在生成：hstu/data'
python3 -m hstu.data.synthetic --output-dir artifacts/hstu/shared/events --n-users 8 --n-items 32 --days 60

# 排序与 MTGR 的 history.jsonl 均记录按整轮成熟标签数汇总的各任务 BCE。
echo '正在生成：hstu/ranking'
python3 -m hstu.ranking.data.prepare \
  --items artifacts/hstu/shared/events/items.txt \
  --requests artifacts/hstu/shared/events/requests.txt \
  --feedback artifacts/hstu/shared/events/feedback.txt \
  --meta-file artifacts/hstu/shared/events/meta.txt \
  --output-dir artifacts/hstu/ranking/data
python3 -m common.sample_checks artifacts/hstu/ranking/data
python3 -m hstu.ranking.train \
  --train-file artifacts/hstu/ranking/data/train.txt \
  --validation-file artifacts/hstu/ranking/data/validation.txt \
  --test-file artifacts/hstu/ranking/data/test.txt \
  --sequences-file artifacts/hstu/ranking/data/sequences.txt \
  --output-dir artifacts/hstu/ranking/model --max-history 20 --epochs 3
mkdir -p artifacts/hstu/ranking/output
python3 -m hstu.ranking.export --checkpoint artifacts/hstu/ranking/model/best.pt --request examples/hstu/ranking/request.txt > artifacts/hstu/ranking/output/scores.json
python3 -m hstu.ranking.evaluate --checkpoint artifacts/hstu/ranking/model/best.pt \
  --test-file artifacts/hstu/ranking/data/test.txt \
  --sequences-file artifacts/hstu/ranking/data/sequences.txt > artifacts/hstu/ranking/output/evaluation.json

echo '正在生成：hstu/retrieval'
python3 -m hstu.retrieval.data.prepare \
  --items artifacts/hstu/shared/events/items.txt \
  --requests artifacts/hstu/shared/events/requests.txt \
  --feedback artifacts/hstu/shared/events/feedback.txt \
  --meta-file artifacts/hstu/shared/events/meta.txt \
  --output-dir artifacts/hstu/retrieval/data
python3 -m common.sample_checks artifacts/hstu/retrieval/data
python3 -m hstu.retrieval.train \
  --train-file artifacts/hstu/retrieval/data/train.txt \
  --validation-file artifacts/hstu/retrieval/data/validation.txt \
  --test-file artifacts/hstu/retrieval/data/test.txt \
  --sequences-file artifacts/hstu/retrieval/data/sequences.txt \
  --output-dir artifacts/hstu/retrieval/model --max-history 20 --epochs 3
python3 -m hstu.retrieval.export --checkpoint artifacts/hstu/retrieval/model/best.pt --requests examples/hstu/retrieval/user_snapshots.txt --output-dir artifacts/hstu/retrieval/output

# MTGR、DIN 和蒸馏共用窗口数据，由数据入口负责组窗和类型转换，模型直接消费批次。
echo '正在生成：mtgr'
python3 -m mtgr.data.synthetic --output-dir artifacts/mtgr/events --n-users 8 --n-items 32 --days 60
python3 -m mtgr.data.prepare \
  --items artifacts/mtgr/events/items.txt \
  --requests artifacts/mtgr/events/requests.txt \
  --feedback artifacts/mtgr/events/feedback.txt \
  --meta-file artifacts/mtgr/events/meta.txt \
  --output-dir artifacts/mtgr/data
python3 -m common.sample_checks artifacts/mtgr/data
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --output-dir artifacts/mtgr/model --epochs 3 --d-model 16 --nhead 2 --num-layers 2
mkdir -p artifacts/mtgr/output
python3 -m mtgr.evaluate --checkpoint artifacts/mtgr/model/best.pt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt > artifacts/mtgr/output/evaluation.json
python3 -m mtgr.export --checkpoint artifacts/mtgr/model/best.pt --request examples/mtgr/request.txt > artifacts/mtgr/output/scores.json

echo '正在生成：multitask'
python3 -m multitask.data.prepare --output-dir artifacts/multitask/data --mode mixed --n-samples 1000
python3 -m common.sample_checks artifacts/multitask/data
for method in equal uwl dwa gradnorm pcgrad mgda; do
  python3 -m multitask.train \
    --train-file artifacts/multitask/data/train.txt \
    --validation-file artifacts/multitask/data/validation.txt \
    --test-file artifacts/multitask/data/test.txt \
    --output-dir artifacts/multitask/$method --method "$method" --epochs 10
done
python3 -m multitask.export --checkpoint artifacts/multitask/pcgrad/best.pt --source artifacts/multitask/data/test.txt --output artifacts/multitask/predictions.txt

echo '正在生成：distillation'
python3 -m mtgr.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --output-dir artifacts/mtgr/teacher --epochs 3
# 在各轮 history.jsonl 中对照 steps 和 skipped_batches，后者不参与优化器更新。
python3 -m din.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --output-dir artifacts/din/baseline --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/logit --method logit --temperature 2 --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/mse --method feature --feature-metric mse --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/cosine --method feature --feature-metric cosine --epochs 3
python3 -m distillation.train \
  --train-file artifacts/mtgr/data/train.txt \
  --validation-file artifacts/mtgr/data/validation.txt \
  --test-file artifacts/mtgr/data/test.txt \
  --sequences-file artifacts/mtgr/data/sequences.txt \
  --teacher-checkpoint artifacts/mtgr/teacher/best.pt --output-dir artifacts/din/relation --method relation --temperature 1 --epochs 3

# 基线及蒸馏模型都重载评估并导出，便于对照阅读。
for method in baseline logit mse cosine relation; do
  mkdir -p "artifacts/din/$method/output"
  python3 -m din.evaluate --checkpoint "artifacts/din/$method/best.pt" \
    --test-file artifacts/mtgr/data/test.txt \
    --sequences-file artifacts/mtgr/data/sequences.txt > "artifacts/din/$method/output/evaluation.json"
  python3 -m din.export --checkpoint "artifacts/din/$method/best.pt" --request examples/mtgr/request.txt > "artifacts/din/$method/output/scores.json"
done
# 对照单商品和整组推荐的字段定义，检查实际导出结果。
python3 - <<'CHECK'
import json
from pathlib import Path

from common.json_io import fingerprint, read_lines
from common.runtime import load_checkpoint
from onerec.data.schema import Recommendation
from tiger.data.schema import Prediction

# 只在生成示例时核对共享样本的来源，推理无需重新计算清单指纹。
manifest, = read_lines(Path('artifacts/mtgr/data/meta.txt'))
expected = fingerprint(manifest)
for root in ('mtgr', 'din'):
    for path in (Path('artifacts') / root).glob('*/best.pt'):
        if load_checkpoint(path)['data_fingerprint'] != expected:
            raise ValueError(f'{path} 与共享样本清单不一致')

for path, schema in [
    (Path('artifacts/tiger/output/recommendations.json'), Prediction),
    *((path, Recommendation) for path in Path('artifacts/onerec').glob('*/*/recommendations.json')),
]:
    result = json.loads(path.read_text(encoding='utf-8'))
    rows = result if schema is Prediction else result['recommendations']
    if not rows or any(set(row) != schema.__required_keys__ for row in rows):
        raise ValueError(f'{path} 的推荐字段与 {schema.__name__} 不一致')
CHECK
printf '全部产物生成完成。阅读入口见 README.md 的本地产物章节。\n'
