#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 {neudet|dspcbsd} {small|medium} PRETRAINED_PTH RUN_DIR" >&2
    exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-python}"
dataset="$1"
variant="$2"
pretrained="$3"
output="$4"

case "${dataset}/${variant}" in
    neudet/small)   side=512; baseline=20; recovery=15 ;;
    neudet/medium)  side=576; baseline=30; recovery=15 ;;
    dspcbsd/small)  side=512; baseline=10; recovery=10 ;;
    dspcbsd/medium) side=576; baseline=15; recovery=10 ;;
    *) echo "Expected neudet or dspcbsd and small or medium." >&2; exit 2 ;;
esac
case "$dataset" in
    neudet) manifest="$root/outputs/data/manifest.json" ;;
    dspcbsd) manifest="$root/outputs/dspcbsd/data/manifest.json" ;;
esac

prune="$root/tools/rfdetr_prune.py"
options=(--variant "$variant" --imgsz "$side")
parent="$output/baseline/checkpoint_best_total.pth"
"$python" "$prune" train "$manifest" "$output/baseline" "${options[@]}" \
    --epochs "$baseline" --workers 4 --pretrained "$pretrained"
"$python" "$prune" importance "$manifest" "$output/taylor_ranking.json" "$parent" "${options[@]}"
"$python" "$prune" make-spec "$output/taylor_ranking.json" "$output/pruning_spec.json"
"$python" "$prune" train "$manifest" "$output/pruned" "${options[@]}" \
    --epochs "$recovery" --workers 4 --parent "$parent" --spec "$output/pruning_spec.json"
