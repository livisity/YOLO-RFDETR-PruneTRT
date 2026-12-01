# Technical notes

## Structured pruning

The native-resolution routes begin from each model’s best in-domain EMA checkpoint. The pruning pass makes two structural edits.

1. **DINOv2 MLP channels.** Run the detector and its training criterion on 300 images from the same training split. For each of the 12 backbone blocks, accumulate the first-order Taylor score `sum(abs(w * grad(w)))` for every hidden neuron across its first linear layer’s weight row and bias and its second linear layer’s weight column. Rank each block independently. Keep 1,024 of 1,536 indices, sorted in their original order. Rebuild the two linear layers from the selected rows and columns and copy the second layer’s bias.
2. **GroupDETR queries.** Slice the first 100 of 300 entries within every training group in both the learned query features and reference-point embeddings. The decoder processes 100 queries per group and inference uses one group with a Top-K limit of 100. The trained backbone has six attention heads per block. Small and Medium use three and four decoder layers, respectively.

The smaller dense network starts recovery fine-tuning with a new optimizer, cosine scheduling, a one-epoch warmup, and learning rates of `2e-5` for the detector and `3e-5` for the backbone. NEU-DET uses 15 recovery epochs and DsPCBSD+ uses 10. Training uses per-batch multi-scale augmentation. Validation, Taylor ranking, static export, and deployment use a fixed native size of 512 for Small or 576 for Medium. [Implementation](../tools/rfdetr_prune.py)

The separate 640 × 640 NEU-DET ablation evaluates attention head removal, MLP narrowing, and physical query removal. Selection uses validation AP against a continued-training control initialized from the same parent. The selected pair contains MLP channels and queries. The Top-K-only control changes the output budget to isolate changes due to decoding. [Ablation results](../benchmarks/pruning_ablation_neudet.csv)

## Training and validation scale

The RF-DETR 1.12.1 fused optimizer/EMA wrapper can fall back to per-parameter updates when its layout checks reject a compiled model. This project uses native `AdamW(fused=True)` and batched `torch._foreach` EMA updates. Four DataLoader workers feed each GPU, Kornia performs GPU augmentation, and learning-rate values are logged every 50 optimizer steps. The recorded combined training comparison measures 1.426 and 2.270 iterations/s before and after optimization. [Training throughput](../benchmarks/training_throughput.csv)

The native-resolution results use Eager execution. In a controlled Inductor comparison, the multi-scale projector, channels-last LayerNorm, and windowed DINOv2 attention showed activation drift. The largest absolute activation difference reached 4.53 and restoring the same EMA weights outside the compiled graph reduced validation AP by 2.0–4.22 pp in that comparison. The Eager training path checks that restored EMA weights produce identical outputs on the same input. [Training and restore code](../tools/rfdetr_prune.py)

For YOLO, the Ultralytics history uses its internal AP integrator. Multiply each logged `metrics/mAP50-95(B)` value by the ratio of the frozen FP32 checkpoint’s `pycocotools` COCOeval mAP50:95 to the highest logged value. This gives a peak-anchored history on the independent validation scale. For RF-DETR, plot `val/ema_mAP_50_95` directly. The archived training checkpoints specify the Vernier COCO backend and `maxDets=500`. All four independent FP32 scores below each plot use `pycocotools` and `maxDets=100`. [Per-epoch values and FP32 anchors](../benchmarks/training_curves.csv)

The baseline RF-DETR runs start from published COCO weights with a DINOv2 backbone. The recorded schedules run for 10 and 15 epochs on DsPCBSD+ and 20 and 30 epochs on NEU-DET for Small and Medium, respectively. YOLO runs for 50 epochs on DsPCBSD+ and 100 on NEU-DET. [Training histories](../benchmarks/training_curves.csv)

## Benchmark protocol

| Dataset | Train | Validation | Test | Split |
| --- | ---: | ---: | ---: | --- |
| DsPCBSD+ | 8,208 | 1,025 | 1,026 | Keep the official training set and stratify the official validation set by complete label set |
| NEU-DET | 1,437 | 180 | 180 | Use the fixed NEU-DET-corrected split at revision `cbb799e5e5b8198d6228d94778f835082e42883c` |

COCO AP is evaluated in original image coordinates at `maxDets=100` with an inference score floor of 0.001. Mixed AP evaluates images with at least two annotated classes (237 of the DsPCBSD+ test images and 15 of the NEU-DET test images). For NEU-DET, this subset metric is computed from the archived native FP16 detections after reproducing the recorded full-test AP for every route. APsmall uses the COCO area range. [DsPCBSD+ benchmark](../benchmarks/dspcbsd_benchmark.csv) · [NEU-DET benchmark](../benchmarks/neudet_benchmark.csv)

Operating points use class-aware matching at IoU 0.50. The F1 threshold and the lowest threshold allowing at most 0.5 false positives per image are selected on FP32 validation, then applied to the held-out test detections. The qualitative figures use the F1 threshold. The CSV includes realized test FP/img at the validation budget threshold.

The C++17 runner times one CUDA stream at batch 1 on one RTX 3090. The native benchmark cycles through 32 evenly spaced cached test images, warms up for 100 frames, then times 1,000. Pure engine p50 is the median CUDA event time around enqueue. The remaining stages capture preprocessing, host-to-device copy, device-to-host copy, postprocessing, and end-to-end wall time. Engine size is the serialized plan in MiB.

### Inference contracts

| Head | Input preprocessing | Decode |
| --- | --- | --- |
| YOLO raw | RGB float32 in `[0, 1]`, square fast path or letterbox | Decode scores and `cxcywh`, then class-aware NMS at IoU 0.65 |
| YOLO end-to-end | Same YOLO preprocessing | Consume the static one-to-one Top-K output in `xyxy` coordinates |
| RF-DETR | RGB square bilinear resize and ImageNet normalization | Convert normalized `cxcywh` to original pixels, apply sigmoid and Top-K across query–class pairs, and exclude the background slot |

FP32 engines disable TF32 for numerical comparisons. Static RF-DETR ONNX files carry two FP32 outputs for boxes and logits. PyTorch and ONNX comparisons match queries to account for potential changes in row order when scores are close. Across eight RF-DETR routes, the largest absolute difference between PyTorch best-checkpoint AP and the TensorRT FP32 validation AP through ONNX is 0.474 pp. [Parity data](../benchmarks/train_deploy_parity.json) · [C++ decoder](../cpp_deploy/include/detection.hpp)

## Explicit Q/DQ INT8

The separate NEU-DET precision sweep calibrates on 300 training images using the same FP32 tensors produced by the C++ letterbox path. ONNX Runtime writes symmetric S8 Q/DQ around convolutions, using per-channel weights and per-tensor activations. Biases remain FP32. TensorRT builds the strongly typed graph and checks engine layer information for INT8 execution.

In this sweep, test mAP50:95 changes by −6.35 pp from FP32 to INT8 for YOLO11s with distribution focal loss (DFL), and −1.37 pp for the DFL-free YOLO26s (one-to-one). The numbers describe the complete detectors and their export paths. [Precision and timing results](../benchmarks/yolo_int8_quantization.csv)

## Reproduce the exports and figures

After preparing NEU-DET and building the C++ runner, write a validation list for export checks and calibrate the Q/DQ graph from the training-only list.

~~~bash
manifest=outputs/data/manifest.json
work=outputs/neudet/yolo-export
mkdir -p "$work"
python tools/evaluate.py list "$manifest" val "$work/references.txt" --sample 3
build/yolo_trt preprocess-list "$work/references.txt" "$work/references.f32" 640 raw
python tools/export_onnx.py yolo11s --manifest "$manifest" \
  --weights outputs/neudet/yolo11s/weights/best.pt \
  --reference-tensors "$work/references.f32" --output "$work/model_fp32.onnx"

python tools/evaluate.py list "$manifest" calibration "$work/calibration.txt"
build/yolo_trt preprocess-list "$work/calibration.txt" "$work/calibration.f32" 640 raw
python tools/quantize_onnx.py yolo11s --manifest "$manifest" \
  --calibration-tensors "$work/calibration.f32" \
  --onnx "$work/model_fp32.onnx" --output "$work/model_int8_qdq.onnx"
bash scripts/run_trt_build_and_eval.sh "$work/model_int8_qdq.onnx" \
  "$manifest" "$work/trt" int8 raw 640 0 300 "$work/model_fp32.onnx"
~~~

Export YOLO26s with `--head end2end` for the one-to-one route or `--head raw` for the one-to-many route. Standard RF-DETR and combined-pruned Release checkpoints use the architecture stored in each checkpoint. Use `rfdetr_prune.py export --spec` with a custom pruning specification for other structures.

Rebuild the four SVGs from the checked-in benchmark tables, or regenerate the detection grids after preparing both datasets. The grid fixture records original-pixel boxes and the frozen thresholds for the selected cases. The generator also accepts explicit image roots.

~~~bash
python tools/generate_readme_assets.py --vectors-only
python tools/generate_readme_assets.py
~~~

## Upstream models and test images

- **RF-DETR.** Model architecture and pretrained weights from Roboflow. [RF-DETR source and license](https://github.com/roboflow/rf-detr)
- **Ultralytics YOLO.** YOLO11 and YOLO26 assets retain the upstream terms, including the AGPL-3.0 model license or the applicable Enterprise license. [Ultralytics model licensing](https://www.ultralytics.com/license)
- **DsPCBSD+.** Example images by Shengping Lv et al., annotated with ground truth and detector outputs in the comparison grids. [DsPCBSD+ dataset, CC BY 4.0](https://doi.org/10.6084/m9.figshare.24970329) · [Dataset paper](https://doi.org/10.1038/s41597-024-03656-8)
- **NEU-DET.** Example images from the NEU Surface Defect Database by Kechen Song and Yunhui Yan, via the KeenForgeAI corrected split. The corrected split’s license notice describes its CC BY 4.0 modifications and the unspecified license for the underlying images. [NEU-DET-corrected license notice](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected/blob/cbb799e5e5b8198d6228d94778f835082e42883c/LICENSE) · [Original dataset paper](https://doi.org/10.1016/j.apsusc.2013.08.123)
