#!/usr/bin/env bash
set -euo pipefail

# COSMOS CC3M-recap training config following the paper/repo defaults.
# Defaults target 4 nodes x 4 A100 GPUs. Override env vars for your cluster.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_ACTIVATE="${VENV_ACTIVATE:-$ROOT_DIR/cosmos_env/bin/activate}"

NNODES="${NNODES:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-12802}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
RDZV_ID="${RDZV_ID:-cosmos_cc3m_a100}"

LOGS_DIR="${LOGS_DIR:-$ROOT_DIR/logs}"
EXP_NAME="${EXP_NAME:-cc3m_a100_paper}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT_DIR/datasets/pretrain/cc3m_recap/{00000..00575}.tar}"
TRAIN_NUM_SAMPLES="${TRAIN_NUM_SAMPLES:-2823019}"
VAL_DATA="${VAL_DATA:-coco}"
DATA_ROOT_DIR="${DATA_ROOT_DIR:-$ROOT_DIR/datasets/retrieval}"

source "$VENV_ACTIVATE"
cd "$ROOT_DIR/src"

torchrun \
  --nproc_per_node="$NPROC_PER_NODE" \
  --nnodes="$NNODES" \
  --rdzv_id="$RDZV_ID" \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  --rdzv_backend=c10d \
  -m main \
  --logs-dir "$LOGS_DIR" \
  --name "$EXP_NAME" \
  --model ViT-B-16 \
  --dataset-type webdataset \
  --lr 5e-4 \
  --warmup 2000 \
  --epochs 32 \
  --train-data "$TRAIN_DATA" \
  --train-num-samples "$TRAIN_NUM_SAMPLES" \
  --val-data "$VAL_DATA" \
  --data-root-dir "$DATA_ROOT_DIR" \
  --batch-size 64 \
  --precision amp \
  --workers 16 \
  --save-frequency 1 \
  --log-every-n-steps 200 \
  --wd 0.5 \
  --beta1 0.9 \
  --beta2 0.98 \
  --eps 1e-8 \
  --use-imagecrop-aug \
  --global-crops-number 2 \
  --local-crops-number 6 \
  --crop-scale 0.4 \
  --caption-sampling-mode textcrop \
  --num-sampled-captions 8 \
  --momentum-teacher 0.999 \
  --fix-momentum \
  --output-all \
  --attentional-pool \
  --cosmos
