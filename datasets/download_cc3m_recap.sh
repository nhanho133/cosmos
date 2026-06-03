#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANNOTATION="${ANNOTATION:-$ROOT_DIR/datasets/pretrain/annotations/cc3m_3long_3short_1raw_captions_url.csv}"
NORMALIZED="${NORMALIZED:-$ROOT_DIR/datasets/pretrain/annotations/cc3m_recap_img2dataset.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/datasets/pretrain/cc3m_recap}"
PYTHON_BIN="${PYTHON_BIN:-/home/tachau/pytorchenv/bin/python}"
IMG2DATASET_BIN="${IMG2DATASET_BIN:-/home/tachau/pytorchenv/bin/img2dataset}"

PROCESSES="${PROCESSES:-8}"
THREADS="${THREADS:-32}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
SAMPLE_LIMIT="${SAMPLE_LIMIT:-0}"
NUMBER_SAMPLE_PER_SHARD="${NUMBER_SAMPLE_PER_SHARD:-5000}"

if [[ ! -f "$NORMALIZED" ]] || ! head -n 1 "$NORMALIZED" | grep -q '^url,caption,'; then
  "$PYTHON_BIN" "$ROOT_DIR/datasets/prepare_cc3m_recap_csv.py" \
    --input "$ANNOTATION" \
    --output "$NORMALIZED"
fi

INPUT="$NORMALIZED"
if [[ "$SAMPLE_LIMIT" != "0" ]]; then
  mkdir -p "$OUTPUT_DIR"
  INPUT="$OUTPUT_DIR/cc3m_recap_sample_${SAMPLE_LIMIT}.csv"
  "$PYTHON_BIN" "$ROOT_DIR/datasets/prepare_cc3m_recap_csv.py" \
    --input "$ANNOTATION" \
    --output "$INPUT" \
    --limit "$SAMPLE_LIMIT"
fi

"$IMG2DATASET_BIN" \
  --url_list "$INPUT" \
  --input_format csv \
  --url_col url \
  --caption_col caption \
  --output_format webdataset \
  --output_folder "$OUTPUT_DIR" \
  --processes_count "$PROCESSES" \
  --thread_count "$THREADS" \
  --image_size "$IMAGE_SIZE" \
  --resize_mode keep_ratio \
  --number_sample_per_shard "$NUMBER_SAMPLE_PER_SHARD" \
  --save_additional_columns '["raw_caption","shortIB_captions","longIB_captions","shortSV_captions","longSV_captions","shortLLA_captions","longLLA_captions"]'
