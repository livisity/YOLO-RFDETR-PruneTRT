#!/usr/bin/env bash
set -euo pipefail

if (( $# < 6 || $# > 9 )); then
    echo "Usage: $0 ONNX MANIFEST RUN_DIR {fp32|fp16|int8} {raw|end2end|rfdetr} INPUT_SIZE [QUERIES [TOP_K [FP32_ONNX]]]" >&2
    exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-python}"
runner="${YOLO_TRT:-$root/build/yolo_trt}"
onnx="$1"
manifest="$2"
output="$3"
precision="$4"
head="$5"
side="$6"
queries="${7:-0}"
top_k="${8:-300}"
fp32_onnx="${9:-$onnx}"

if [[ "$precision" == int8 && $# -ne 9 ]]; then
    echo "Supply the matching FP32 ONNX as the ninth argument for INT8 validation." >&2
    exit 2
fi

mkdir -p -- "$output"
builder="$root/tools/build_engine.py"
evaluator="$root/tools/evaluate.py"
options=(--manifest "$manifest" --head "$head" --imgsz "$side" --queries "$queries" --top-k "$top_k")
"$python" "$builder" "$fp32_onnx" "$output/fp32.engine" fp32 "${options[@]}"
if [[ "$precision" != fp32 ]]; then
    "$python" "$builder" "$onnx" "$output/$precision.engine" "$precision" "${options[@]}"
fi
for split in val test; do
    "$python" "$evaluator" list "$manifest" "$split" "$output/$split.txt"
done
"$python" "$evaluator" list "$manifest" test "$output/benchmark.txt" --sample 32
"$runner" infer "$output/fp32.engine" "$head" "$output/val.txt" "$output/val_detections.tsv" 0.001 0.65
"$runner" infer "$output/$precision.engine" "$head" "$output/test.txt" "$output/test_detections.tsv" 0.001 0.65
"$python" "$evaluator" score "$manifest" "$output/val_detections.tsv" \
    "$output/test_detections.tsv" "$output/metrics.json"
threshold="$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["thresholds"]["f1"])' "$output/metrics.json")"
"$runner" bench "$output/$precision.engine" "$head" "$output/benchmark.txt" \
    "$output/timings.csv" "$threshold" 0.65 100 1000 32 > "$output/latency.json"
printf 'Results in %s\n' "$output"
