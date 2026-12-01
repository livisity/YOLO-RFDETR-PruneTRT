from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from rfdetr import RFDETR, RFDETRSmall
from rfdetr.export._runtime.decode import decode_detections
from rfdetr.export._runtime.preprocess import preprocess_to_nchw
from scipy.optimize import linear_sum_assignment

from common import CLASSES, DATASET, IMAGE_SIZE, MANIFEST, SCORE_FLOOR, deployment_meta, meta_path, read_json, write_json
from evaluate import ground_truth
from export_onnx import graph_summary, runtime_session
from rfdetr_validation import compare_queries, require_deployment_parity, require_smoke_parity


def fresh_model(weights: Path, device: str) -> RFDETRSmall:
    return RFDETRSmall(resolution=IMAGE_SIZE, pretrain_weights=str(weights), device=device)


def audit_datasets(model: RFDETRSmall, settings: dict, output: Path, manifest_path: Path = MANIFEST) -> None:
    from rfdetr.training import RFDETRDataModule

    manifest = read_json(manifest_path)
    classes = tuple(manifest["classes"])
    datamodule = RFDETRDataModule(model.model_config, model.get_train_config(**settings))
    audit_datamodule(datamodule, manifest, classes, model.model_config.resolution, output)


def audit_datamodule(datamodule, manifest: dict, classes, side: int, output: Path) -> None:
    datamodule.setup("fit")
    datamodule.setup("test")
    evidence = {}
    for split, frames in manifest["splits"].items():
        dataset = getattr(datamodule, f"_dataset_{split}")
        expected = {Path(frame["image"]).name: (frame, boxes)
                    for frame, boxes in zip(frames, ground_truth(frames))}
        coco = dataset.coco
        categories = [coco.cats[index]["name"] for index in range(len(classes))]
        if len(dataset) != len(frames) or tuple(categories) != tuple(classes):
            raise RuntimeError(f"RF-DETR {split} loader count or class map disagrees with the manifest")
        seen = set()
        max_box_delta = 0.0
        for image_id in dataset.ids:
            path = Path(coco.imgs[image_id]["file_name"]).resolve()
            frame, boxes = expected[path.name]
            expected_path = (Path(manifest["dataset_root"]) / frame["image"]).resolve()
            if path != expected_path or path in seen:
                raise RuntimeError(f"RF-DETR {split} loader has an unexpected or repeated path: {path}")
            seen.add(path)
            actual = [(box["category_id"], *box["bbox"]) for box in coco.imgToAnns[image_id]]
            original = [(box.label, *box.xywh) for box in boxes]
            if len(actual) != len(original):
                raise RuntimeError(f"RF-DETR {split} loader annotations disagree with the manifest: {path}")
            if actual:
                errors = np.abs(np.asarray(actual)[:, None] - np.asarray(original)[None, :]).max(axis=2)
                found, expected_boxes = linear_sum_assignment(errors)
                delta = float(errors[found, expected_boxes].max())
                if delta > 1e-3:
                    raise RuntimeError(f"RF-DETR {split} loader boxes disagree with the manifest: {path}")
                max_box_delta = max(max_box_delta, delta)
        evidence[split] = {"images": len(dataset), "boxes": len(coco.anns), "class_names": categories,
                           "max_box_coordinate_delta_px": max_box_delta}
    samples, _ = next(iter(datamodule.val_dataloader()))
    val_input = list(samples.tensors.shape)
    if val_input[1:] != [3, side, side]:
        raise RuntimeError(f"RF-DETR validation produced unexpected dimensions: {val_input}")
    write_json(output, {"dataset_revision": manifest["revision"], "splits": evidence, "val_batch_shape": val_input})
    print(f"Verified native splits, annotation boxes, and validation input {val_input}", flush=True)


def train(weights: Path, output: Path, resume: Path | None) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Training requires exactly one visible CUDA device")
    if (output / "last.ckpt").is_file() and resume is None:
        raise RuntimeError(f"{output} already has a training checkpoint; pass --resume to continue it")
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "dataset_dir": str(DATASET.resolve()), "dataset_file": "yolo",
        "output_dir": str(output), "epochs": 100, "batch_size": 4, "grad_accum_steps": 8,
        "num_workers": 0, "pin_memory": False, "run_test": False, "seed": 42,
        "multi_scale": False, "checkpoint_interval": 10, "tensorboard": False,
        "class_names": list(CLASSES),
    }
    if resume:
        settings["resume"] = str(resume.resolve())
    model = fresh_model(weights, "cuda")
    audit_datasets(model, settings, output / "dataset_audit.json")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model.train(**settings)
    if not (output / "checkpoint_best_total.pth").is_file():
        raise RuntimeError("RF-DETR training did not produce a best checkpoint")
    write_json(output / "run.json", {
        "settings": settings, "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "elapsed_seconds": perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "versions": {name: version(name) for name in ("rfdetr", "torch", "torchvision", "pytorch-lightning")},
    })


def reference_input(path: Path, side: int) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot decode reference image {path}")
    return preprocess_to_nchw(Image.fromarray(bgr[:, :, ::-1]), side, side)


def export(
    weights: Path, output: Path, listing: Path, preprocessed: Path, reference: Path, pretrained: bool,
    *, classes=CLASSES, side: int = IMAGE_SIZE, model=None, smoke: bool = False, decoded: Path | None = None,
) -> None:
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = fresh_model(weights, "cpu") if pretrained else RFDETR.from_checkpoint(weights, device="cpu")
    if not pretrained and list(model.class_names) != list(classes):
        raise RuntimeError(f"Unexpected fine-tuned class map: {model.class_names}")
    files = [Path(row) for row in listing.read_text(encoding="utf-8").splitlines()]
    tensors = np.memmap(preprocessed, dtype=np.float32, mode="r", shape=(len(files), 1, 3, side, side))
    if decoded is None:
        maximum_errors = [float(np.max(np.abs(tensor - reference_input(path, side))))
                          for path, tensor in zip(files, tensors)]
    else:
        maximum_errors = []
        with decoded.open("rb") as stream:
            for path, tensor in zip(files, tensors):
                with Image.open(path) as image:
                    width, height = image.size
                values = stream.read(width * height * 3)
                bgr = np.frombuffer(values, dtype=np.uint8).reshape(height, width, 3)
                expected = preprocess_to_nchw(Image.fromarray(bgr[:, :, ::-1]), side, side)
                maximum_errors.append(float(np.max(np.abs(tensor - expected))))
            if stream.read(1):
                raise RuntimeError("Unexpected trailing bytes in decoded BGR reference")
    if max(maximum_errors) > 4e-4:
        raise RuntimeError(f"C++ RGB resize and normalization mismatch: {maximum_errors}")

    network = model.model.model.eval()
    model_size = sum(parameter.numel() for parameter in network.parameters())
    torch_outputs = []
    with torch.inference_mode():
        for feed in tensors:
            result = network(torch.from_numpy(feed.copy()))
            torch_outputs.append((result["pred_boxes"].numpy(), result["pred_logits"].numpy()))
    model.export(
        output_dir=str(output), output_name="model_fp32", format="onnx", shape=(side, side),
        opset_version=17, batch_size=1, dynamic_batch=False, verbose=False,
    )
    source = output / "model_fp32.onnx"
    info = graph_summary(source)
    input_shape, dets_shape, labels_shape = info["shapes"]
    if (input_shape != [1, 3, side, side] or info["outputs"] != ["dets", "labels"]
        or dets_shape != [1, model.model_config.num_queries, 4] or labels_shape[:2] != dets_shape[:2]
        or (not pretrained and labels_shape[-1] != len(classes) + 1)):
        raise RuntimeError(f"Unexpected RF-DETR native output contract: {info['shapes']}")
    num_select = model.model_config.num_select
    info.update({
        "parameters": model_size, "queries": dets_shape[1], "class_slots": labels_shape[-1],
        "classes": None if pretrained else list(classes),
        "background_slot": None if pretrained else len(classes),
        "pretrained_audit": pretrained, "top_k": num_select,
        "preprocessing": f"BGR to RGB, float /255, {side}x{side} bilinear half-pixel, ImageNet mean/std",
        "onnxruntime_reference_optimization": "basic",
        "preprocess_reference_input": "shared C++ decoded BGR" if decoded else "independently decoded images",
    })
    # Extended fusions can move near-equal encoder TopK scores across rank boundaries.
    session = runtime_session(source, graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
    expected = []
    parity = []
    for path, feed, (pt_boxes, pt_logits), input_error in zip(files, tensors, torch_outputs, maximum_errors):
        dets, logits = session.run(None, {info["inputs"][0]: feed})
        try:
            comparison = compare_queries((pt_boxes, pt_logits), (dets, logits))
            if pretrained:
                require_smoke_parity(comparison)
            elif smoke:
                require_deployment_parity(comparison)
        except RuntimeError as error:
            raise RuntimeError(f"PyTorch vs ONNX output mismatch for {path.name}") from error
        expected.append(np.concatenate((dets.ravel(), logits.ravel())))
        parity.append({"image": path.name, "cxx_input_max_abs": input_error, **comparison})
    np.stack(expected).astype(np.float32).tofile(reference)
    write_json(output / "graph.json", {**info, "reference": parity})
    if not pretrained:
        write_json(meta_path(source), deployment_meta("rfdetr", side, classes, queries=dets_shape[1], num_select=num_select))
    print(f"Verified PyTorch and ONNX on {len(files)} inputs, output {dets_shape} and {labels_shape}", flush=True)


def decode_reference(raw: Path, listing: Path, queries: int, output: Path, *, classes=CLASSES,
                     num_select: int = 300, threshold: float = 0.05) -> None:
    images = listing.read_text(encoding="utf-8").splitlines()
    slots = len(classes) + 1
    values = np.fromfile(raw, dtype=np.float32).reshape(len(images), queries * (4 + slots))
    with output.open("w", encoding="utf-8") as stream:
        for index, (image, row) in enumerate(zip(images, values)):
            with Image.open(image) as source:
                size = source.size
            dets = row[:4 * queries].reshape(queries, 4)
            logits = row[4 * queries:].reshape(queries, slots)
            write_decode(stream, index, size, dets, logits, threshold, num_select=num_select)


def write_decode(stream, index: int, size: tuple[int, int], dets: np.ndarray, logits: np.ndarray,
                 threshold: float, *, num_select: int = 300) -> None:
    prediction = decode_detections(dets, logits, size, threshold=threshold,
                                   num_select=num_select, background_class_id=-1)
    for label, score, (x1, y1, x2, y2) in zip(prediction.class_id, prediction.confidence, prediction.xyxy):
        if x2 > x1 and y2 > y1:
            print(index, int(label), float(score), float(x1), float(y1), float(x2), float(y2),
                  sep="\t", file=stream)


def validation_predictions(weights: Path, graph: Path, listing: Path, tensors: Path, output: Path) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Validation parity requires exactly one visible GPU for PyTorch")
    network = RFDETR.from_checkpoint(weights, device="cuda").model.model.eval().to("cuda")
    session = runtime_session(graph, graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
    name = session.get_inputs()[0].name
    files = listing.read_text(encoding="utf-8").splitlines()
    inputs = np.memmap(tensors, dtype=np.float32, mode="r", shape=(len(files), 1, 3, IMAGE_SIZE, IMAGE_SIZE))
    threshold = float(np.nextafter(np.float32(SCORE_FLOOR), np.float32("-inf")))
    py_file, ort_file = (output / f"{runtime}_val.tsv" for runtime in ("pytorch", "onnxruntime"))
    py_temporary, ort_temporary = (path.with_suffix(".partial") for path in (py_file, ort_file))
    with (py_temporary.open("w", encoding="utf-8") as py_stream,
          ort_temporary.open("w", encoding="utf-8") as ort_stream, torch.inference_mode()):
        for index, (image, feed) in enumerate(zip(files, inputs)):
            with Image.open(image) as source:
                size = source.size
            prediction = network(torch.from_numpy(feed.copy()).to("cuda"))
            pt_boxes, pt_logits = (prediction[key][0].cpu().numpy() for key in ("pred_boxes", "pred_logits"))
            boxes, logits = session.run(None, {name: feed})
            write_decode(py_stream, index, size, pt_boxes, pt_logits, threshold)
            write_decode(ort_stream, index, size, boxes[0], logits[0], threshold)
    py_temporary.replace(py_file)
    ort_temporary.replace(ort_file)
    print(f"Decoded {len(files)} identical validation inputs with PyTorch CUDA FP32 and ONNX Runtime CPU")


def audit_checkpoints(directory: Path) -> None:
    settings = read_json(directory / "run.json")["settings"]
    epochs, interval = settings["epochs"], settings["checkpoint_interval"]
    checkpoints = {}
    for epoch in range(interval, epochs + 1, interval):
        path = directory / f"checkpoint_{epoch - 1}.ckpt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if int(checkpoint["epoch"]) != epoch - 1:
            raise RuntimeError(f"Recorded epoch does not match interval checkpoint {path}")
        checkpoints[str(epoch)] = path.name
    best = torch.load(directory / "checkpoint_best_total.pth", map_location="cpu", weights_only=True, mmap=True)
    source = best["best_total_source"]
    source_file = directory / f"checkpoint_best_{source}.pth"
    full_best = torch.load(source_file, map_location="cpu", weights_only=True, mmap=True)
    best_weights, source_weights = best["model"], full_best["model"]
    if best_weights.keys() != source_weights.keys() or any(
        not torch.equal(weights, source_weights[key]) for key, weights in best_weights.items()
    ):
        raise RuntimeError(f"The deployment weights differ from {source_file.name}")
    best_epoch = int(full_best["epoch"]) + 1
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        validation = {int(row["epoch"]) + 1: float(row["val/mAP_50_95"])
                      for row in csv.DictReader(stream) if row.get("val/mAP_50_95") and row.get("epoch")}
    if list(sorted(validation)) != list(range(1, epochs + 1)) or best_epoch != max(validation, key=validation.get):
        raise RuntimeError("Validation AP must exist at each epoch and select the recorded best checkpoint")
    write_json(directory / "checkpoint_selection.json", {
        "epochs": epochs, "best_epoch": best_epoch, "best_source": source_file.name,
        "best_validation_map50_95": validation[best_epoch],
        "final_validation_map50_95": validation[epochs], "archive_checkpoints_by_one_based_epoch": checkpoints,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF-DETR Small and export its native static ONNX.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("weights", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--resume", type=Path)
    exporting = commands.add_parser("export")
    for path in ("weights", "output", "listing", "preprocessed", "reference"):
        exporting.add_argument(path, type=Path)
    exporting.add_argument("--pretrained", action="store_true")
    decoding = commands.add_parser("decode-reference")
    decoding.add_argument("raw", type=Path)
    decoding.add_argument("listing", type=Path)
    decoding.add_argument("queries", type=int)
    decoding.add_argument("output", type=Path)
    auditing = commands.add_parser("audit-checkpoints")
    auditing.add_argument("directory", type=Path)
    validation = commands.add_parser("validation-predictions")
    for name in ("weights", "graph", "listing", "tensors", "output"):
        validation.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.weights, args.output, args.resume)
    elif args.command == "export":
        export(args.weights, args.output, args.listing, args.preprocessed, args.reference, args.pretrained)
    elif args.command == "decode-reference":
        decode_reference(args.raw, args.listing, args.queries, args.output)
    elif args.command == "audit-checkpoints":
        audit_checkpoints(args.directory)
    else:
        validation_predictions(args.weights, args.graph, args.listing, args.tensors, args.output)


if __name__ == "__main__":
    main()
