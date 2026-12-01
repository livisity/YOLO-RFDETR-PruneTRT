from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort

from common import CLASSES, IMAGE_SIZE, MANIFEST, MODELS, OUTPUTS, deployment_meta, meta_path, read_json, write_json


def graph_summary(path: Path) -> dict:
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    shapes = [[dim.dim_value for dim in tensor.type.tensor_type.shape.dim]
              for tensor in [*graph.graph.input, *graph.graph.output]]
    return {
        "inputs": [tensor.name for tensor in graph.graph.input],
        "outputs": [tensor.name for tensor in graph.graph.output],
        "shapes": shapes,
        "opsets": {entry.domain or "ai.onnx": entry.version for entry in graph.opset_import},
        "operators": dict(sorted(Counter(node.op_type for node in graph.graph.node).items())),
        "onnx_ir_version": graph.ir_version,
    }


def runtime_session(path: Path, *, graph_optimization_level=None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    if graph_optimization_level is not None:
        options.graph_optimization_level = graph_optimization_level
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def export_model(weights: Path, output: Path, model_name: str, tensors: np.ndarray, *, head: str | None = None,
                 classes=CLASSES, side: int = IMAGE_SIZE) -> dict:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    default_head = MODELS[model_name]
    head = head or default_head
    end_to_end = head == "end2end"
    # For a dual-head checkpoint this exporter selects raw outputs with nms=None.
    export_nms = None if default_head == "end2end" and head == "raw" else False
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary_weights = Path(scratch) / "best.pt"
        shutil.copyfile(weights, temporary_weights)
        model = YOLO(str(temporary_weights))
        exported = Path(model.export(
            format="onnx", opset=17, imgsz=side, batch=1, device="cpu",
            dynamic=False, simplify=False, nms=export_nms, max_det=300,
        ))
        summary = graph_summary(exported)
        stride = [int(value) for value in model.model.stride]
        locations = sum((side // value)**2 for value in stride)
        expected = [[1, 3, side, side], [1, 300, 6] if end_to_end else [1, 4 + len(classes), locations]]
        if summary["shapes"] != expected or summary["operators"].get("NonMaxSuppression", 0):
            raise RuntimeError(f"Unexpected {model_name} export contract: {summary}")
        if end_to_end and not summary["operators"].get("TopK"):
            raise RuntimeError("YOLO26 export does not contain the end-to-end top-k head")

        reference = model.model.to("cpu").eval().float()
        if len(reference.names) != len(classes) or tuple(reference.names[index] for index in range(len(classes))) != tuple(classes):
            raise RuntimeError("Checkpoint class map differs from the deployment manifest")
        if default_head == "end2end":
            reference.end2end = end_to_end
            reference.set_head_attr(max_det=300)
        reference.fuse(verbose=False)
        parameters = sum(parameter.numel() for parameter in reference.parameters())
        session = runtime_session(exported)
        input_name = session.get_inputs()[0].name
        comparisons = []
        with torch.inference_mode():
            for tensor in tensors:
                feed = tensor[None].copy()
                pt = reference(torch.from_numpy(feed))
                if isinstance(pt, (tuple, list)):
                    pt = pt[0]
                torch_output = pt.detach().numpy()[0]
                ort_output = session.run(None, {input_name: feed})[0][0]
                comparisons.append(compare_outputs(torch_output, ort_output, end_to_end))
        exported.replace(output)
    metadata = deployment_meta(head, side, classes)
    write_json(meta_path(output), metadata)
    return {**summary, **metadata, "parameters": parameters, "reference": comparisons}


def compare_outputs(reference: np.ndarray, candidate: np.ndarray, end_to_end: bool) -> dict:
    if reference.shape != candidate.shape or not np.isfinite(candidate).all():
        raise RuntimeError("Nonfinite model output or incorrect reference shape")
    if end_to_end:
        # Alternate order at a tied score can change top-k rows. Compare matched detections.
        reference = reference[reference[:, 4] >= 0.05]
        candidate = candidate[candidate[:, 4] >= 0.05]
        coordinate_errors = []
        score_errors = []
        used = set()
        for row in reference:
            matches = [index for index, other in enumerate(candidate) if index not in used and row[5] == other[5]]
            if not matches:
                raise RuntimeError("ONNX parity lost an end-to-end class above the audit score")
            best = min(matches, key=lambda index: float(np.max(np.abs(row[:4] - candidate[index, :4]))))
            used.add(best)
            coordinate_errors.append(float(np.max(np.abs(row[:4] - candidate[best, :4]))))
            score_errors.append(float(abs(row[4] - candidate[best, 4])))
        if len(used) != len(candidate):
            raise RuntimeError("ONNX parity added an end-to-end detection above the audit score")
        coordinates = max(coordinate_errors, default=0.0)
        scores = max(score_errors, default=0.0)
        compared = len(reference)
    else:
        errors = np.abs(reference - candidate)
        coordinates = float(errors[:4].max())
        scores = float(errors[4:].max())
        compared = reference.shape[1]
    if coordinates > 0.02 or scores > 0.002:
        raise RuntimeError(f"PyTorch/ONNX parity exceeded 0.02 input px or 0.002 score: {coordinates}, {scores}")
    return {"compared": compared, "max_coordinate_error_input_px": coordinates, "max_score_error": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained static ONNX model and check its output contract.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--reference-tensors", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--head", choices=("raw", "end2end"))
    args = parser.parse_args()
    dataset = read_json(args.manifest)
    side = args.imgsz
    tensors = np.memmap(args.reference_tensors, dtype=np.float32, mode="r").reshape(-1, 3, side, side)
    target = args.output or OUTPUTS / "onnx" / args.model / "model_fp32.onnx"
    weights = args.weights or OUTPUTS / "training" / args.model / "weights" / "best.pt"
    summary = export_model(weights, target, args.model, tensors, head=args.head,
                           classes=dataset.get("classes", CLASSES), side=side)
    summary["dataset_revision"] = dataset["revision"]
    write_json(target.parent / "graph.json", summary)
    print(f"{args.model}: {summary['shapes']}, {len(summary['reference'])} PyTorch/ONNX comparisons")


if __name__ == "__main__":
    main()
