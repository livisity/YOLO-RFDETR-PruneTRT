from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import IMAGE_SIZE, MANIFEST, MODELS, OUTPUTS, read_json, write_json
from export_onnx import graph_summary, runtime_session


class TensorReader(CalibrationDataReader):
    def __init__(self, input_name: str, file: Path, samples: int, side: int):
        self.name = input_name
        self.tensors = np.memmap(file, mode="r", dtype=np.float32).reshape(-1, 3, side, side)
        if len(self.tensors) != samples:
            raise ValueError(f"Expected {samples} calibration inputs, found {len(self.tensors)}")
        self.rewind()

    def get_next(self):
        tensor = next(self.iterator, None)
        return None if tensor is None else {self.name: tensor[None]}

    def rewind(self):
        self.iterator = iter(self.tensors)


def validate_qdq(path: Path) -> dict:
    summary = graph_summary(path)
    model = onnx.load(path)
    params = {entry.name: entry for entry in model.graph.initializer}
    qdq = [node for node in model.graph.node if node.op_type in {"QuantizeLinear", "DequantizeLinear"}]
    if not summary["operators"].get("QuantizeLinear") or not summary["operators"].get("DequantizeLinear"):
        raise RuntimeError("INT8 model does not contain explicit ONNX Q/DQ")
    per_channel = 0
    for node in qdq:
        scale = numpy_helper.to_array(params[node.input[1]])
        zero = numpy_helper.to_array(params[node.input[2]])
        if not np.isfinite(scale).all() or (scale <= 0).any() or zero.dtype != np.int8 or zero.any():
            raise RuntimeError(f"Non-symmetric S8 quantization parameters in {node.name}")
        per_channel += int(scale.size > 1)
    if per_channel == 0:
        raise RuntimeError("Per-channel convolution weights were not quantized")
    return {**summary, "per_channel_qdq_nodes": per_channel}


def quantize(source: Path, target: Path, tensors: Path, count: int,
             *, preprocessing: str = "C++ deployment Letterbox tensor") -> dict:
    source_summary = graph_summary(source)
    input_name = source_summary["inputs"][0]
    side = source_summary["shapes"][0][-1]
    reader = TensorReader(input_name, tensors, count, side)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        inferred = Path(scratch) / "shapes.onnx"
        quant_pre_process(source, inferred, skip_optimization=True)
        convolutions = [node.name for node in onnx.load(inferred).graph.node if node.op_type == "Conv"]
        temporary = Path(scratch) / "qdq.onnx"
        quantize_static(
            inferred, temporary, reader, quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            # ORT 1.19 also reads Softmax ranges when adjusting ranges of the selected Conv nodes.
            op_types_to_quantize=["Conv", "Softmax"], nodes_to_quantize=convolutions,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "CalibTensorRangeSymmetric": True,
                "CalibMaxIntermediateOutputs": 16,
                "QuantizeBias": False,
                "DedicatedQDQPair": True,
            },
        )
        report = validate_qdq(temporary)
        if any(report[key] != source_summary[key] for key in ("inputs", "outputs", "shapes")):
            raise RuntimeError("Q/DQ graph changed the input or output contract")
        results = runtime_session(temporary).run(None, {input_name: reader.tensors[:1]})
        if any(list(result.shape) != shape or not np.isfinite(result).all()
               for result, shape in zip(results, report["shapes"][1:])):
            raise RuntimeError("Q/DQ graph produced a nonfinite or incorrectly shaped output")
        temporary.replace(target)
    return {**report, "calibration_samples": count, "calibration_method": "MinMax", "quantized_ops": ["Conv"],
            "preprocessing": preprocessing, "weights": "symmetric S8 per output channel",
            "activations": "symmetric S8 per tensor", "bias": "FP32"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an explicit symmetric S8 ONNX Q/DQ graph.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--calibration-tensors", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--onnx", type=Path, help="Static FP32 source model.")
    parser.add_argument("--output", type=Path, help="Destination for the Q/DQ graph.")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    calibration = manifest["calibration_images"]
    training = {row["image"] for row in manifest["splits"]["train"]}
    if len(calibration) != 300 or len(set(calibration)) != 300 or not set(calibration) <= training:
        raise RuntimeError("Calibration must use 300 unique training images")
    directory = OUTPUTS / "onnx" / args.model
    output = args.output or directory / "model_int8_qdq.onnx"
    summary = quantize(args.onnx or directory / "model_fp32.onnx", output, args.calibration_tensors, len(calibration))
    write_json(output.with_suffix(".quantization.json"), {**summary, "dataset_revision": manifest["revision"]})
    print(f"{args.model}: {summary['operators']['QuantizeLinear']} Q and {summary['operators']['DequantizeLinear']} DQ")


if __name__ == "__main__":
    main()
