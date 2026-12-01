# YOLO-RFDETR-PruneTRT

[![License](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Release](https://img.shields.io/badge/models-v1.0.0-6545d7)](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/tag/v1.0.0)

Industrial defect detection with YOLO11s, YOLO26s, and RF-DETR. This repository benchmarks each detector at its native input size, measures the effect of physically pruning RF-DETR, and provides a C++17 TensorRT 10 runner for reproducing the deployment comparisons.

![Test COCO AP against TensorRT FP16 engine latency on DsPCBSD+ and NEU-DET](assets/pareto_accuracy_latency.svg)

## Highlights

- **59.2% higher steady-state training throughput** in the recorded RF-DETR training comparison, from 1.426 to 2.270 iterations/s.
- **Smaller dense RF-DETR models** through Taylor-ranked DINOv2 MLP pruning and per-group GroupDETR query slicing. On DsPCBSD+, RF-DETR-Small drops from 2.359 to 2.079 ms in the FP16 engine while test mAP50:95 moves from 50.97% to 50.78%.
- **Cross-framework validation** from PyTorch through static ONNX to TensorRT FP32. The largest validation mAP50:95 gap across eight RF-DETR routes is 0.47 percentage points.

## How RF-DETR is pruned

Start from the best in-domain exponential moving average (EMA) checkpoint. Keep the top 1,024 of 1,536 Taylor-ranked channels per DINOv2 MLP and the first 100 of 300 queries within each GroupDETR group. Recovery fine-tuning precedes a static FP32 ONNX export and a local TensorRT FP16 build. [Pruning method and deployment contracts](docs/technical_notes.md#structured-pruning)

![Taylor-ranked MLP channel slicing, per-group decoder query slicing, recovery fine-tuning, and export](assets/pruning_workflow.svg)

## Training convergence

The plots compare the four baseline detectors. YOLO11s and YOLO26s train at 640 × 640. RF-DETR-Small and Medium use native 512 × 512 and 576 × 576 validation inputs, respectively. The RF-DETR runs start from Roboflow’s pretrained weights with a DINOv2 backbone and reach their logged peak in fewer epochs on these splits. [Training curves CSV](benchmarks/training_curves.csv)

![Validation traces for the four baseline detectors and their independent FP32 COCOeval scores](assets/convergence_4models.svg)

Stars mark the best checkpoints. YOLO curves are scaled so each peak equals its FP32 validation AP from **pycocotools COCOeval** with `maxDets=100`. The RF-DETR traces retain their logged EMA COCO AP from Vernier with `maxDets=500`. The numbers below both panels give the independent FP32 `maxDets=100` result for every checkpoint. [Alignment details](docs/technical_notes.md#training-and-validation-scale)

## Main benchmarks

All rows report the held-out test split using TensorRT FP16, batch 1, on one NVIDIA RTX 3090. AP fields are percentages. **Mixed AP** is mAP50:95 on images with at least two annotated classes. **Recall @ FP/img ≤ 0.5** uses the threshold selected at that false-positive budget on FP32 validation. The CSVs include realized test FP/img and p50/p95 for preprocessing, transfers, the engine, postprocessing, and end-to-end latency. [Benchmark protocol](docs/technical_notes.md#benchmark-protocol)

### DsPCBSD+

| Model | Post-proc | Resolution | Params (M) | FP16 engine (MiB) | mAP50 | mAP50:95 | APsmall | Mixed AP | Recall @ FP/img ≤ 0.5 | TRT FP16 engine p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | Class-aware NMS | 640 × 640 | 9.42 | 20.76 | 82.49 | 49.18 | 43.29 | 44.91 | 81.75 | 1.712 |
| YOLO26s (one-to-one) | NMS-free | 640 × 640 | 9.47 | 21.02 | 82.40 | 48.81 | 43.42 | 45.05 | 80.69 | 1.865 |
| YOLO26s (one-to-many) | Class-aware NMS | 640 × 640 | 9.47 | 20.97 | 83.45 | 49.53 | 43.86 | 45.72 | 84.25 | 1.880 |
| RF-DETR-Small | Sigmoid Top-K | 512 × 512 | 31.82 | 58.77 | 85.55 | 50.97 | 45.56 | 46.86 | 84.05 | 2.359 |
| RF-DETR-Small (Pruned) | Sigmoid Top-K | 512 × 512 | 26.42 | 49.60 | 84.84 | 50.78 | 44.30 | 46.26 | 83.55 | 2.079 |
| RF-DETR-Medium | Sigmoid Top-K | 576 × 576 | 33.40 | 61.86 | 85.65 | 51.39 | 44.97 | 47.14 | 84.85 | 2.668 |
| RF-DETR-Medium (Pruned) | Sigmoid Top-K | 576 × 576 | 28.00 | 52.64 | 85.96 | 51.11 | 42.85 | 47.19 | 84.65 | 2.512 |

[Download the DsPCBSD+ benchmark CSV](benchmarks/dspcbsd_benchmark.csv)

### NEU-DET

| Model | Post-proc | Resolution | Params (M) | FP16 engine (MiB) | mAP50 | mAP50:95 | APsmall | Mixed AP | Recall @ FP/img ≤ 0.5 | TRT FP16 engine p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | Class-aware NMS | 640 × 640 | 9.43 | 20.75 | 74.89 | 42.51 | 23.98 | 38.79 | 68.57 | 1.774 |
| YOLO26s (one-to-one) | NMS-free | 640 × 640 | 9.95 | 21.07 | 72.94 | 41.92 | 19.47 | 38.25 | 70.95 | 1.930 |
| YOLO26s (one-to-many) | Class-aware NMS | 640 × 640 | 9.95 | 21.24 | 75.82 | 42.78 | 20.97 | 37.71 | 72.14 | 1.952 |
| RF-DETR-Small | Sigmoid Top-K | 512 × 512 | 31.81 | 58.81 | 76.84 | 46.68 | 42.49 | 38.56 | 67.86 | 2.385 |
| RF-DETR-Small (Pruned) | Sigmoid Top-K | 512 × 512 | 26.41 | 49.64 | 75.13 | 45.36 | 45.79 | 37.88 | 66.43 | 2.110 |
| RF-DETR-Medium | Sigmoid Top-K | 576 × 576 | 33.39 | 61.88 | 76.50 | 47.91 | 49.15 | 42.75 | 69.52 | 2.750 |
| RF-DETR-Medium (Pruned) | Sigmoid Top-K | 576 × 576 | 27.98 | 52.67 | 76.50 | 47.18 | 47.22 | 40.90 | 66.67 | 2.546 |

[Download the NEU-DET benchmark CSV](benchmarks/neudet_benchmark.csv)

![Parameter count, engine size, and engine latency for the baseline and pruned RF-DETR models](assets/pruning_compression_bars.svg)

## Ablation and deployment verification

| Experiment | Result |
| --- | --- |
| RF-DETR training throughput | 1.426 → 2.270 iterations/s (+59.2%) |
| NEU-DET single-factor ablation | MLP channels and decoder queries gave the best validation AP among the three factors tested |
| RF-DETR validation parity | Largest absolute PyTorch-to-TensorRT FP32 gap of 0.47 pp across eight routes, via static ONNX |
| YOLO INT8 sensitivity on NEU-DET | Explicit Q/DQ INT8 changed test mAP50:95 by −6.35 pp for YOLO11s and −1.37 pp for YOLO26s (one-to-one), relative to FP32 |

<details>
<summary>Training throughput and pruning ablation</summary>

DataLoader workers overlap input preparation with device work. Learning-rate logging follows the Lightning logging interval, and native fused AdamW and foreach EMA reduce per-step overhead. The throughput result compares the full training stacks. [Training throughput CSV](benchmarks/training_throughput.csv)

The pruning-sensitivity study uses a separate RF-DETR-Small run at 640 × 640. The continued-training control starts from the same baseline checkpoint as the pruned variants. Evaluation of the native 512 and 576 models appears in the main tables.

| Configuration | Best train-val mAP50:95 (%) | FP16 test mAP50:95 (%) | Engine p50 (ms) |
| --- | ---: | ---: | ---: |
| Baseline | 43.74 | 44.50 | 2.737 |
| Top-K-only control | 43.74 | 44.51 | 2.716 |
| Continued-training control | 43.77 | 43.68 | 2.746 |
| Attention heads | 42.67 | 43.40 | 2.592 |
| MLP channels | 44.28 | 44.49 | 2.652 |
| Decoder queries | 44.47 | 43.73 | 2.676 |
| MLP channels and decoder queries | 44.11 | 43.56 | 2.581 |

[Download the pruning ablation CSV](benchmarks/pruning_ablation_neudet.csv)

</details>

<details>
<summary>RF-DETR validation AP across PyTorch, ONNX, and TensorRT</summary>

Each route exports the best PyTorch checkpoint to static FP32 ONNX and builds the FP32 TensorRT engine from that graph.

| Dataset | Model | PyTorch val AP (%) | TensorRT FP32 val AP (%) | Δ (pp) |
| --- | --- | ---: | ---: | ---: |
| NEU-DET | RF-DETR-Small | 44.26 | 43.93 | -0.33 |
| NEU-DET | RF-DETR-Small (Pruned) | 43.84 | 43.57 | -0.28 |
| NEU-DET | RF-DETR-Medium | 43.48 | 43.01 | -0.47 |
| NEU-DET | RF-DETR-Medium (Pruned) | 42.92 | 42.69 | -0.23 |
| DsPCBSD+ | RF-DETR-Small | 52.64 | 52.48 | -0.16 |
| DsPCBSD+ | RF-DETR-Small (Pruned) | 52.47 | 52.22 | -0.25 |
| DsPCBSD+ | RF-DETR-Medium | 53.63 | 53.44 | -0.19 |
| DsPCBSD+ | RF-DETR-Medium (Pruned) | 53.42 | 53.24 | -0.18 |

[Download the validation parity JSON](benchmarks/train_deploy_parity.json)

</details>

<details>
<summary>YOLO FP32, FP16, and explicit Q/DQ INT8 on NEU-DET</summary>

| Model | Precision | mAP50:95 (%) | Δ vs. FP32 (pp) | Engine p50 (ms) | End-to-end p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO11s | FP32 | 42.59 | 0.00 | 3.445 | 6.229 |
| YOLO11s | FP16 | 42.51 | -0.07 | 1.711 | 4.689 |
| YOLO11s | Explicit Q/DQ INT8 | 36.24 | -6.35 | 3.546 | 6.426 |
| YOLO26s (one-to-one) | FP32 | 41.94 | 0.00 | 3.630 | 6.329 |
| YOLO26s (one-to-one) | FP16 | 41.92 | -0.02 | 1.865 | 4.718 |
| YOLO26s (one-to-one) | Explicit Q/DQ INT8 | 40.57 | -1.37 | 3.991 | 6.728 |

[Download the INT8 benchmark CSV](benchmarks/yolo_int8_quantization.csv)

</details>

## Qualitative results

The grids show the same test images across detector routes. Prediction boxes use the confidence thresholds frozen on FP32 validation. Counts use class-aware matching at IoU 0.50. Dashed pink boxes show missed annotations.

![DsPCBSD+ examples of dense small defects, mixed classes, and false-positive-prone clutter](assets/qualitative_dspcbsd.png)

![NEU-DET examples of scratches, inclusions, crazing, and patches](assets/qualitative_neudet.png)

<details>
<summary>FP16 and explicit Q/DQ INT8 prediction examples</summary>

Confidence scores appear beside each prediction. The per-image IoU is the mean for matched boxes. The examples show how the exported YOLO11s and YOLO26s detectors respond to the same quantization workflow.

![NEU-DET scratch and inclusion localization under FP16 and INT8 in YOLO11s and YOLO26s](assets/qualitative_int8_dfl.png)

</details>

## Quick start

The training scripts use Python 3.12 and one NVIDIA GPU. The inference runner requires a C++17 compiler, CMake 3.18+, a matching CUDA toolkit and TensorRT 10 SDK, and OpenCV development headers. The TensorRT Python bindings should match the installed SDK.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install "tensorrt-cu12>=10,<11"
source scripts/env.example.sh

python tools/prepare_neudet.py --download
# Download DsPCBSD+.zip from the dataset link below, then prepare it.
python tools/prepare_dspcbsd.py --archive datasets/DsPCBSD+.zip

"$CMAKE" -S cpp_deploy -B build -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build build --parallel
~~~

Set `TENSORRT_ROOT`, `CUDAToolkit_ROOT`, or `OpenCV_DIR` when using custom SDK locations. Dataset sources and split definitions are in the [benchmark protocol](docs/technical_notes.md#benchmark-protocol).

### Fine-tune and prune

~~~bash
mkdir -p outputs/pretrained
curl -fL https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth \
  -o outputs/pretrained/rf-detr-small.pth
bash scripts/run_train_and_prune.sh neudet small \
  outputs/pretrained/rf-detr-small.pth outputs/neudet/rfdetr-small

python tools/train_yolo.py yolo11s --epochs 100 --imgsz 640 --batch 32 \
  --output outputs/neudet/yolo11s
~~~

The RF-DETR script trains the baseline, ranks MLP channels on 300 training images, writes the pruning specification, and fine-tunes the structurally pruned model. Use `medium` with the upstream Medium checkpoint to run at 576 × 576. Pass `dspcbsd` for the PCB split. [RF-DETR upstream weights](https://github.com/roboflow/rf-detr#detection)

For the PCB YOLO runs, pass `--data outputs/dspcbsd/data/data.yaml --epochs 50 --batch 32 --nbs 32 --workers 4 --optimizer AdamW --lr0 0.001` and choose a new output directory. The same entry point accepts `yolo26s`.

### Export, build, and benchmark

Use the exported ONNX below, or download `rfdetr-small-pruned-neudet-512.onnx` from the Model Zoo and pass its path to the same build script.

~~~bash
manifest=outputs/data/manifest.json
run=outputs/neudet/rfdetr-small
python tools/evaluate.py list "$manifest" val "$run/references.txt" --sample 3
build/yolo_trt preprocess-list "$run/references.txt" "$run/inputs.f32" 512 rfdetr
build/yolo_trt bgr-list "$run/references.txt" "$run/decoded.bgr"

python tools/rfdetr_prune.py export "$manifest" "$run/onnx" \
  "$run/pruned/checkpoint_best_total.pth" "$run/references.txt" "$run/onnx.f32" \
  "$run/inputs.f32" --decoded "$run/decoded.bgr" --variant small --imgsz 512

bash scripts/run_trt_build_and_eval.sh "$run/onnx/model_fp32.onnx" \
  "$manifest" "$run/trt" fp16 rfdetr 512 100 100
~~~

The script builds FP32 and FP16 engines, picks the operating thresholds from FP32 validation, and writes test metrics and a stage-by-stage timing CSV. You can run the compiled profiler directly on the same prepared list.

~~~bash
confidence="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["thresholds"]["f1"])' "$run/trt/metrics.json")"
build/yolo_trt bench "$run/trt/fp16.engine" rfdetr "$run/trt/benchmark.txt" \
  "$run/trt/repeated-timings.csv" "$confidence" 0.65 100 1000 32
~~~

Choose `raw` for YOLO11s or YOLO26s (one-to-many), `end2end` for YOLO26s (one-to-one), and `rfdetr` for RF-DETR. [YOLO export, explicit INT8, and figure reproduction](docs/technical_notes.md#reproduce-the-exports-and-figures)

## Model Zoo

Release [`v1.0.0`](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/tag/v1.0.0) contains the best PyTorch checkpoints and selected static FP32 ONNX exports. The AP column gives the corresponding TensorRT FP16 test mAP50:95. YOLO26s archives contain both heads and the named ONNX export uses the one-to-one head. Build TensorRT engines locally for the target GPU and SDK.

### DsPCBSD+ checkpoints

| Model | Input | Test mAP50:95 (%) | Release file | SHA-256 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s | 640 × 640 | 49.18 | [yolo11s-dspcbsd-640.pt](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo11s-dspcbsd-640.pt) | `7b8ed0c8dcc8b46bfd212cfa11d5cf5fdbf7a6cb57bdb89fb9c94b1b805eae30` |
| YOLO26s (one-to-one) | 640 × 640 | 48.81 | [yolo26s-dspcbsd-640.pt](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo26s-dspcbsd-640.pt) | `6664f75c5343f3d102834c601c097f1afb935fd3536a32a84366c8e1caf7db18` |
| RF-DETR-Small | 512 × 512 | 50.97 | [rfdetr-small-dspcbsd-512.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-dspcbsd-512.pth) | `aafdb5a44fc46cc9057337dd140b7d49370f9c0acbb356688dbb8c60aa87ba29` |
| RF-DETR-Small (Pruned) | 512 × 512 | 50.78 | [rfdetr-small-pruned-dspcbsd-512.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-pruned-dspcbsd-512.pth) | `76637969c8261918cd41f42d07117e9ca137641c5c2918b5016562f58ccdaf03` |
| RF-DETR-Medium | 576 × 576 | 51.39 | [rfdetr-medium-dspcbsd-576.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-dspcbsd-576.pth) | `36366f87c203687283fbfe92c9fdb2cbca19f952fef5011efd9550ac6d1a73ec` |
| RF-DETR-Medium (Pruned) | 576 × 576 | 51.11 | [rfdetr-medium-pruned-dspcbsd-576.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-pruned-dspcbsd-576.pth) | `0444614690b29d9ff28709550c36e9584bc8a4d8d0ffa6fa0afd9664b2bd8191` |
| RF-DETR-Small (Pruned) | 512 × 512 | 50.78 | [rfdetr-small-pruned-dspcbsd-512.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-pruned-dspcbsd-512.onnx) | `238ec40cdebb7ae88745984665c54ccb7e55b0f450ae957f31892b16e07ec953` |
| RF-DETR-Medium (Pruned) | 576 × 576 | 51.11 | [rfdetr-medium-pruned-dspcbsd-576.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-pruned-dspcbsd-576.onnx) | `44ffe4240793877345acf28a01bb92d6dab3aab965af83622186282251c4ee9b` |
| YOLO11s | 640 × 640 | 49.18 | [yolo11s-dspcbsd-640.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo11s-dspcbsd-640.onnx) | `59a176809ef7dae6dd1cc26ed2a6a1b1d77af392518e5c0c3d4ee40a5d7c3d63` |
| YOLO26s (one-to-one) | 640 × 640 | 48.81 | [yolo26s-one-dspcbsd-640.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo26s-one-dspcbsd-640.onnx) | `dfcc6bdf86930f33575bde401d669b938c5cea853875e5adf2096ba61caf7ec2` |

### NEU-DET checkpoints

| Model | Input | Test mAP50:95 (%) | Release file | SHA-256 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s | 640 × 640 | 42.51 | [yolo11s-neudet-640.pt](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo11s-neudet-640.pt) | `a6b457ea1061d307670f02ef6d7f89eb2fe5df53cadd59123fb7a237f6d7bb5a` |
| YOLO26s (one-to-one) | 640 × 640 | 41.92 | [yolo26s-neudet-640.pt](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo26s-neudet-640.pt) | `2aa795004d7e8d5cb12dcec683525bbc995080f35af6c3e99e1c62535d039832` |
| RF-DETR-Small | 512 × 512 | 46.68 | [rfdetr-small-neudet-512.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-neudet-512.pth) | `a898dfb472bd99392f6fa854dc57815e9f9f196c111c93f21ec4022c3dcc5988` |
| RF-DETR-Small (Pruned) | 512 × 512 | 45.36 | [rfdetr-small-pruned-neudet-512.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-pruned-neudet-512.pth) | `3448e422b1c257ffc420ea57bce7bd57460da4f9ff1d8c0efbd69da646c1b49d` |
| RF-DETR-Medium | 576 × 576 | 47.91 | [rfdetr-medium-neudet-576.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-neudet-576.pth) | `e98005a71e6901cec9e0ddb5fb984d3a95a58bf29e4fe3f13e9156cd956f4be3` |
| RF-DETR-Medium (Pruned) | 576 × 576 | 47.18 | [rfdetr-medium-pruned-neudet-576.pth](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-pruned-neudet-576.pth) | `08138e453f42c276b538f7b5096a2459d73de190b75802f13437726dae0f3a0f` |
| RF-DETR-Small (Pruned) | 512 × 512 | 45.36 | [rfdetr-small-pruned-neudet-512.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-small-pruned-neudet-512.onnx) | `5d1fe198c774a8d4ca3b5f10d51f51cdd9913a01c2b8aa2ec0636039dfdf1204` |
| RF-DETR-Medium (Pruned) | 576 × 576 | 47.18 | [rfdetr-medium-pruned-neudet-576.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/rfdetr-medium-pruned-neudet-576.onnx) | `a5c896fc50a1b8017bcdfc867003433ecf3eaffa928df0238a2b777eaf9fb5de` |
| YOLO11s | 640 × 640 | 42.51 | [yolo11s-neudet-640.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo11s-neudet-640.onnx) | `eea6cdfb65cd7fca00b81b09a39533405de97ee4337d475e542418f252dbb1c4` |
| YOLO26s (one-to-one) | 640 × 640 | 41.92 | [yolo26s-one-neudet-640.onnx](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/yolo26s-one-neudet-640.onnx) | `2d9db006d3b7ea31014f99f96facfb3a5e9afc9cdfdb1059737e5ffdbf475593` |

Verify the downloaded assets using the SHA-256 checksum file and `sha256sum -c SHA256SUMS.txt`. [SHA256SUMS.txt](https://github.com/livisity/YOLO-RFDETR-PruneTRT/releases/download/v1.0.0/SHA256SUMS.txt)

## License and credits

The repository code is distributed under Apache 2.0. Upstream model assets and dataset material carry their respective terms. [Repository license](LICENSE) · [Model and dataset attribution](docs/technical_notes.md#upstream-models-and-test-images)
