from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tensorrt as trt

from common import PRECISIONS, deployment_meta, meta_path, read_json, write_json


def build(source: Path, output: Path, precision: str, *, optimization_level: int | None = None) -> dict:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    creation = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if precision == "int8" else 0
    network = builder.create_network(creation)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse {source}\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.max_aux_streams = 0
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if optimization_level is not None:
        config.builder_optimization_level = optimization_level
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build {precision} engine from {source}")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError(f"TensorRT could not deserialize freshly built engine {output}")
    tensors = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        dtype = engine.get_tensor_dtype(name)
        if dtype != trt.float32:
            raise RuntimeError(f"Deployment runner expects FP32 I/O: {name} is {dtype}")
        tensors.append({
            "name": name, "shape": list(engine.get_tensor_shape(name)), "dtype": str(dtype),
            "mode": str(engine.get_tensor_mode(name)),
        })

    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    int8_layer_records = sum("int8" in json.dumps(layer).lower() for layer in layers.get("Layers", []))
    if precision == "int8" and int8_layer_records == 0:
        raise RuntimeError("Engine Inspector found no INT8 format or tactic evidence for explicit Q/DQ")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".engine.partial")
    temporary.write_bytes(plan)
    temporary.replace(output)
    write_json(output.with_suffix(".layers.json"), layers)
    return {
        "precision": precision,
        "tensorrt": trt.__version__,
        "strongly_typed": precision == "int8",
        "auxiliary_streams": engine.num_aux_streams,
        "builder_optimization_level": config.builder_optimization_level,
        "tf32": False,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "io": tensors,
        "size_bytes": output.stat().st_size,
        "int8_layer_records": int8_layer_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and inspect TensorRT 10 engines.")
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("precision", choices=PRECISIONS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--head", choices=("raw", "end2end", "rfdetr"), required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--queries", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=300)
    parser.add_argument("--optimization-level", type=int, choices=range(6))
    args = parser.parse_args()
    if args.head == "rfdetr" and args.queries < 1:
        parser.error("--queries is required for RF-DETR")
    classes = read_json(args.manifest)["classes"]
    meta = deployment_meta(args.head, args.imgsz, classes, queries=args.queries, num_select=args.top_k)
    info = build(args.onnx, args.output, args.precision, optimization_level=args.optimization_level)
    write_json(meta_path(args.output), meta)
    write_json(args.output.with_suffix(".json"), info)
    print(f"{args.precision}: {info['size_bytes']} B, {info['int8_layer_records']} INT8 layer records")


if __name__ == "__main__":
    main()
