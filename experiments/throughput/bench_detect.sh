#!/usr/bin/env bash
# The detect worker on the first N frames of every camera, decoding on the CPU and on the GPU; shards compared.
#   bench_detect.sh NAME DATASET_JSON VITPOSE_ONNX [FRAMES]      (PYTHONPATH must hold PyNvVideoCodec if not installed)
set -u
NAME=$1; DATASET=$2; VITPOSE=$3; FRAMES=${4:-600}
PY=/c/Users/iantw/git/data_management/.venv/Scripts/python.exe
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=/c/data_engine_data/_scratch/throughput/detect
YOLO=/c/Users/iantw/git/data_management/models/yolov8x-pose-p6-curated-v6-1280.onnx
for MODE in cpu gpu; do
  rm -rf "$OUT/${NAME}_$MODE"; mkdir -p "$OUT/${NAME}_$MODE"
  START=$(date +%s.%N)
  "$PY" "$HERE/src/data_engine/workers/detect_trt.py" --dataset-json "$DATASET" --out "$OUT/${NAME}_$MODE/raw" --yolo "$YOLO" \
      --vitpose "$VITPOSE" --limit "$FRAMES" --decode $MODE --record "$OUT/${NAME}_$MODE/decoder.json" > "$OUT/${NAME}_$MODE.log" 2>&1
  CODE=$?
  END=$(date +%s.%N)
  echo "$NAME $MODE: exit $CODE, wall $(echo "$END - $START" | bc) s; $(grep -E 'decoding' "$OUT/${NAME}_$MODE.log" | tail -1); last status $(grep rate_fps "$OUT/${NAME}_$MODE.log" | tail -1)"
done
/c/Users/iantw/git/data_engine/.venv/Scripts/python.exe "$HERE/experiments/throughput/compare_shards.py" "$OUT/${NAME}_cpu/raw" "$OUT/${NAME}_gpu/raw"
