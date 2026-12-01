from __future__ import annotations

import argparse
import csv
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from rfdetr import RFDETRMedium, RFDETRSmall
from rfdetr.config import RFDETRMediumConfig, RFDETRSmallConfig, TrainConfig
from rfdetr.models._defaults import MODEL_DEFAULTS
from rfdetr.models.backbone.dinov2_with_windowed_attn import Dinov2WithRegistersAttention, Dinov2WithRegistersMLP
from rfdetr.models.lwdetr import build_criterion_from_config, build_model_from_config
from rfdetr.models.weights import _slice_query_param_per_group
from rfdetr.training import RFDETRDataModule, RFDETREMACallback, RFDETRModelModule, build_trainer, seed_everything

from common import DECODER_LAYERS, MLP_WIDTH, PRUNED_MLP_WIDTH, pruning_spec as spec, read_json, write_json
from rfdetr_model import audit_datamodule, decode_reference, export, reference_input

NO_PRETRAIN = replace(MODEL_DEFAULTS, force_no_pretrain=True)


class PruningModelModule(RFDETRModelModule):
    @property
    def _use_fused_adamw_ema(self) -> bool:
        # rfdetr 1.12.1's FusedAdamWEMA._supported rejects compiled layouts and silently
        # falls back to non-fused Python AdamW (~150+ ms/step); keep native AdamW(fused=True).
        return False

    def _log_learning_rates(self, optimizer) -> None:
        interval = self.trainer.log_every_n_steps
        # Use Lightning's logging cadence before converting Python scalars to device tensors.
        if interval > 0 and (self.global_step + 1) % interval == 0:
            super()._log_learning_rates(optimizer)


def normalized_spec(shape: dict, variant: str | None = None) -> dict:
    selected = shape.get("variant", variant or ("small" if shape["decoder_indices"] == [0, 1, 2] else "medium"))
    if variant is not None and selected != variant:
        raise ValueError(f"Pruning spec describes {selected}, expected {variant}")
    return spec(shape["queries"], shape["num_select"], shape["decoder_indices"], shape["attention_head_indices"],
                variant=selected, mlp=shape.get("mlp_neuron_indices"))


def model_config(classes, shape: dict, weights: Path | None, variant="medium", device="cpu",
                 *, compile: bool = False, side: int = 640):
    factory = RFDETRMediumConfig if variant == "medium" else RFDETRSmallConfig
    return factory(device=device, resolution=side, num_classes=len(classes), pretrain_weights=weights,
                   num_queries=shape["queries"], num_select=shape["num_select"], dec_layers=len(shape["decoder_indices"]),
                   compile=compile, cuda_graphs=False)


def attention_blocks(model):
    blocks = [part for part in model.modules() if isinstance(part, Dinov2WithRegistersAttention)]
    if len(blocks) != 12:
        raise RuntimeError("Expected 12 windowed DINOv2 attention blocks")
    return blocks


def apply_heads(model, shape: dict) -> None:
    for part, retained in zip(attention_blocks(model), shape["attention_head_indices"], strict=True):
        part.prune_heads(set(range(6)) - set(retained))
        if part.attention.num_attention_heads != len(retained):
            raise RuntimeError("Structured attention head count mismatch")


def mlp_blocks(model):
    blocks = [part for part in model.modules() if isinstance(part, Dinov2WithRegistersMLP)]
    if len(blocks) != 12:
        raise RuntimeError("Expected 12 windowed DINOv2 MLP blocks")
    return blocks


@torch.no_grad()
def apply_mlp(model, shape: dict) -> None:
    for block, retained in zip(mlp_blocks(model), shape["mlp_neuron_indices"], strict=True):
        fc1, fc2 = block.fc1, block.fc2
        size = len(retained)
        if size not in (MLP_WIDTH, PRUNED_MLP_WIDTH) or list(retained) != sorted(set(retained)):
            raise ValueError("Expected sorted unique MLP neuron indices at a supported width")
        if retained[0] < 0 or retained[-1] >= fc1.out_features:
            raise ValueError("MLP neuron index is outside the source width")
        if size == fc1.out_features:
            continue
        indices = torch.tensor(retained, dtype=torch.long, device=fc1.weight.device)
        block.fc1 = nn.Linear(fc1.in_features, size, device=fc1.weight.device, dtype=fc1.weight.dtype)
        block.fc2 = nn.Linear(size, fc2.out_features, device=fc2.weight.device, dtype=fc2.weight.dtype)
        block.fc1.weight.copy_(fc1.weight.index_select(0, indices))
        block.fc1.bias.copy_(fc1.bias.index_select(0, indices))
        block.fc2.weight.copy_(fc2.weight.index_select(1, indices))
        block.fc2.bias.copy_(fc2.bias)


def prune_network(model, shape: dict):
    queries = shape["queries"]
    if queries != model.num_queries:
        for name in ("refpoint_embed", "query_feat"):
            weight = getattr(model, name).weight.detach()
            expected = model.num_queries * model.group_detr
            if weight.shape[0] != expected:
                raise RuntimeError("Unexpected GroupDETR query storage")
            trimmed = _slice_query_param_per_group(
                weight, model.num_queries, model.group_detr, queries, model.group_detr)
            setattr(model, name, nn.Embedding.from_pretrained(trimmed.clone(), freeze=False))
        model.num_queries = model.transformer.num_queries = queries
    decoder = model.transformer.decoder
    decoder.layers = nn.ModuleList(decoder.layers[index] for index in shape["decoder_indices"])
    decoder.num_layers = model.transformer.dec_layers = len(decoder.layers)
    apply_heads(model, shape)
    apply_mlp(model, shape)
    return model


def _strip_compile_prefix(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key.removeprefix("_orig_mod."): value for key, value in weights.items()}


def state(path: Path):
    return _strip_compile_prefix(torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"])


def checkpoint_spec(checkpoint: dict) -> dict:
    config = checkpoint["model_config"]
    layers = config["dec_layers"]
    variant = next((name for name, indices in DECODER_LAYERS.items() if len(indices) == layers), None)
    weights = _strip_compile_prefix(checkpoint["model"])
    widths = [weight.shape[0] for name, weight in weights.items() if name.endswith(".mlp.fc1.weight")]
    heads = [weight.shape[0] for name, weight in weights.items() if name.endswith(".attention.attention.query.weight")]
    queries = config["num_queries"]
    if (variant is None or len(widths) != 12 or len(set(widths)) != 1
            or widths[0] not in (MLP_WIDTH, PRUNED_MLP_WIDTH)
            or heads != [384] * 12 or queries not in (100, 300)):
        raise ValueError("Provide --spec for checkpoints outside the standard Small and Medium shapes")
    # A trained checkpoint already contains the selected rows and columns in their stored order.
    return spec(queries, config["num_select"], variant=variant,
                mlp=[list(range(width)) for width in widths])


def restore(path: Path, classes, shape: dict | None = None, variant: str | None = None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    shape = normalized_spec(shape or checkpoint_spec(checkpoint), variant)
    side = checkpoint.get("model_config", {}).get("resolution", 640)
    config = model_config(classes, shape, None, shape["variant"], side=side)
    network = build_model_from_config(config, defaults=NO_PRETRAIN)
    apply_heads(network, shape)
    apply_mlp(network, shape)
    network.load_state_dict(_strip_compile_prefix(checkpoint["model"]), strict=True)
    return config, network


def variant_settings(dataset: dict, output: Path, epochs: int, recovery: bool, *, workers: int = 0,
                     resume: str | None = None) -> TrainConfig:
    # multi_scale must reach the pydantic field through the constructor: model_copy(update=...)
    # would store a raw string and fail with AttributeError when the checkpoint serialises the enum.
    return TrainConfig(dataset_dir=dataset["dataset_root"], dataset_file="yolo", output_dir=output,
                       epochs=epochs, batch_size=16, grad_accum_steps=1, num_workers=workers,
                       pin_memory=False,  # WSL2 caps cudaHostAlloc around ~600 MiB (8 batches x 75 MiB)
                       augmentation_backend="auto", resume=resume,
                       run_test=False, seed=42, multi_scale="per-batch", checkpoint_interval=10, tensorboard=False,
                       class_names=dataset["classes"], use_ema=True, lr=2e-5 if recovery else 1e-4,
                       lr_encoder=3e-5 if recovery else 1.5e-4,
                       warmup_epochs=1.0 if recovery else 0.0, lr_scheduler="cosine")


def audit(dataset: dict, output: Path) -> None:
    classes = dataset["classes"]
    shape = spec(variant="small")
    config = model_config(classes, shape, None, "small")
    settings = variant_settings(dataset, output.parent, 1, False).model_copy(update={"batch_size": 4})
    audit_datamodule(RFDETRDataModule(config, settings), dataset, classes, 640, output)


def train(dataset: dict, output: Path, variant: str, epochs: int, specification: dict, parent: Path | None = None,
          smoke: bool = False, *, workers: int = 0, side: int = 640, pretrained: Path | None = None,
          extra_callbacks=()) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("RF-DETR training expects exactly one selected CUDA device")
    output.mkdir(parents=True, exist_ok=True)
    specification = normalized_spec(specification, variant)
    config_path = output / "pruning_spec.json"
    if config_path.is_file() and normalized_spec(read_json(config_path), variant) != specification:
        raise RuntimeError(f"Existing run has a different pruning spec: {output}")
    write_json(config_path, specification)
    summary = output / "run.json"
    if summary.is_file() and (output / "checkpoint_best_total.pth").is_file():
        previous = read_json(summary)
        runtime = previous.get("training_runtime", {})
        expected_lr = 2e-5 if parent is not None else 1e-4
        expected_warmup = 1.0 if parent is not None else 0.0
        if (previous["epochs"] != epochs or previous.get("input_size", 640) != side
                or runtime.get("compiled") is not False or runtime.get("multi_scale") != "per-batch"
                or runtime.get("lr") != expected_lr or runtime.get("warmup_epochs") != expected_warmup):
            raise RuntimeError("Existing RF-DETR run has a different training budget, input size or Eager multi-scale configuration")
        return
    classes = dataset["classes"]
    seed_everything(42, workers=True)
    last = output / "last.ckpt"
    resume = str(last) if last.is_file() and not smoke else None
    settings = variant_settings(dataset, output, epochs, parent is not None, workers=workers, resume=resume)
    if smoke:
        settings = settings.model_copy(update={"batch_size": 2})
    full_shape = spec(variant=variant)
    original = pretrained.resolve(strict=True) if pretrained is not None else None
    if parent is None and original is None:
        raise ValueError("Baseline training requires --pretrained with the upstream RF-DETR checkpoint")
    if specification == full_shape and parent is None:
        config = model_config(classes, specification, original, variant, compile=False, side=side)
        module = PruningModelModule(config, settings, load_encoder_weights=False)
    else:
        source_config = model_config(classes, full_shape, original if parent is None else None, variant, side=side)
        source = RFDETRModelModule(source_config, settings, load_encoder_weights=False)
        if parent is not None:
            source.model.load_state_dict(state(parent), strict=True)
        network = prune_network(source.model, specification)
        del source
        config = model_config(classes, specification, None, variant, compile=False, side=side)
        module = PruningModelModule(config, settings, load_encoder_weights=False)
        module.model = network
    datamodule = RFDETRDataModule(config, settings)
    # Warmup=1.0 makes the first optimizer step use lr=0 by construction. The recovery smoke
    # therefore runs two steps so the second one is a real, non-zero update of the EMA model.
    steps = 2 if (smoke and parent is not None) else 1
    overrides = {"max_steps": steps, "limit_train_batches": steps, "limit_val_batches": 1} if smoke else {}
    trainer = build_trainer(settings, config, accelerator="gpu", devices=1, num_sanity_val_steps=0,
                            extra_callbacks=extra_callbacks, **overrides)
    print(f"RF-DETR input={side}x{side}, DataLoader workers={settings.num_workers}, "
          f"LR logging interval={trainer.log_every_n_steps} steps", flush=True)
    starting = module.model.class_embed.weight.detach().clone().cpu() if smoke else None
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trainer.fit(module, datamodule, ckpt_path=resume)
    runtime = {"compiled": hasattr(module.model, "_orig_mod"), "cuda_graphs": config.cuda_graphs,
               "fused_adamw": isinstance(trainer.optimizers[0], torch.optim.AdamW) and trainer.optimizers[0].defaults.get("fused") is True,
               "augmentation_backend": datamodule._resolved_augmentation_backend.value,
               "pin_memory": settings.pin_memory, "multi_scale": settings.multi_scale.value,
               "expanded_scales": settings.expanded_scales, "lr": settings.lr,
               "lr_encoder": settings.lr_encoder, "warmup_epochs": settings.warmup_epochs}
    best_path = output / "checkpoint_best_total.pth"
    if not best_path.is_file():
        raise RuntimeError(f"Training did not save best weights at {best_path}")
    if smoke:
        if (runtime["compiled"] is not False or runtime["fused_adamw"] is not True
                or runtime["augmentation_backend"] != "kornia" or runtime["multi_scale"] != "per-batch"):
            raise RuntimeError(f"Smoke training did not use the configured Eager multi-scale stack: {runtime}")
        average = next(cb for cb in trainer.callbacks if isinstance(cb, RFDETREMACallback))
        ema_weights = average.get_ema_model_state_dict()
        if ema_weights is not None:
            ema_weights = _strip_compile_prefix(ema_weights)
        if (trainer.global_step < 1 or ema_weights is None
                or torch.equal(starting, ema_weights["class_embed.weight"].cpu())):
            raise RuntimeError("Smoke optimizer steps did not change the EMA model")
        saved = state(best_path)
        if saved.keys() != ema_weights.keys() or any(
                not torch.equal(saved[key], ema_weights[key].cpu()) for key in saved):
            raise RuntimeError("The saved smoke checkpoint does not contain the EMA update")
        averaged = getattr(average, "_average_model", None) or getattr(average, "_ema_module", None)
        ema_network = averaged.module.model
        ema_network.eval().cpu()
        _, reloaded = restore(best_path, classes, specification)
        reloaded.eval()
        probe = torch.rand(1, 3, side, side, generator=torch.Generator().manual_seed(20261201))
        with torch.inference_mode():
            first, second = ema_network(probe), reloaded(probe)
        drift = {name: float((first[name] - second[name]).abs().max()) for name in ("pred_boxes", "pred_logits")}
        if any(value != 0.0 for value in drift.values()):
            raise RuntimeError(f"Eager EMA and restored checkpoints diverge on a fixed {side}x{side} input: {drift}")
        print(f"Smoke Eager zero-drift forward verified at {side}x{side}: {drift}", flush=True)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("best_total_source") != "ema":
        raise RuntimeError("The RF-DETR deployment checkpoint must select EMA weights")
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        validation = {int(row["epoch"]) + 1: float(row["val/mAP_50_95"])
                      for row in csv.DictReader(stream) if row.get("val/mAP_50_95")}
    if set(validation) != set(range(1, epochs + 1)):
        raise RuntimeError(f"Incomplete per-epoch validation history at {output}: {list(validation)}")
    best_epoch = max(validation, key=validation.get)
    write_json(summary, {"epochs": epochs, "best_epoch": best_epoch, "best_validation_map50_95": validation[best_epoch],
                        "last_validation_map50_95": validation[epochs], "optimizer_updates": trainer.global_step,
                        "elapsed_seconds": perf_counter() - start, "device": torch.cuda.get_device_name(),
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                        "precision": trainer.precision, "variant": variant, "input_size": side,
                        "batch": settings.batch_size, "grad_accum_steps": settings.grad_accum_steps,
                        "num_workers": settings.num_workers, "lr_log_interval": trainer.log_every_n_steps,
                        "dataset_revision": dataset["revision"], "training_runtime": runtime, "smoke": smoke})


def importance(dataset: dict, checkpoint: Path, output: Path, variant: str | None = None, side: int = 640) -> None:
    if output.is_file():
        return
    classes = dataset["classes"]
    saved = checkpoint.parent / "pruning_spec.json"
    shape = normalized_spec(read_json(saved), variant) if saved.is_file() else spec(variant=variant or "medium")
    _, model = restore(checkpoint, classes, shape)
    if shape != spec(variant=shape["variant"]):
        raise ValueError("Taylor ranking expects the unpruned parent model")
    config = model_config(classes, shape, None, shape["variant"], device="cuda", side=side)
    model = model.cuda().train()
    criterion, _ = build_criterion_from_config(config, variant_settings(dataset, output.parent, 1, True))
    criterion = criterion.cuda()
    blocks = attention_blocks(model)
    mlps = mlp_blocks(model)
    frames = {image["image"]: image for image in dataset["splits"]["train"]}
    images = dataset.get("calibration_images") or random.Random(42).sample(sorted(frames), 300)
    if len(set(images)) != 300 or not set(images) <= frames.keys():
        raise ValueError("Taylor importance requires exactly 300 unique training images")
    device = torch.device("cuda")
    scores = torch.zeros((12, 6), dtype=torch.float64, device=device)
    mlp_scores = torch.zeros((12, MLP_WIDTH), dtype=torch.float64, device=device)
    root = Path(dataset["dataset_root"])
    for start in range(0, len(images), 4):
        batch = images[start:start + 4]
        inputs = torch.from_numpy(np.concatenate([reference_input(root / image, side) for image in batch])).to(device)
        targets = [{"labels": torch.tensor([box[0] for box in frames[image]["boxes"]], device=device, dtype=torch.long),
                    "boxes": torch.tensor([box[1:] for box in frames[image]["boxes"]], device=device, dtype=torch.float32)}
                   for image in batch]
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = criterion(model(inputs, targets), targets)
            loss = sum(losses[key] * weight for key, weight in criterion.weight_dict.items() if key in losses)
        loss.backward()
        with torch.no_grad():
            for layer, block in enumerate(blocks):
                for projection in (block.attention.query, block.attention.key, block.attention.value):
                    parameter = projection.weight
                    scores[layer] += (parameter * parameter.grad).abs().reshape(6, -1).sum(1)
                    bias = projection.bias
                    if bias is not None:
                        scores[layer] += (bias * bias.grad).abs().reshape(6, 64).sum(1)
                parameter = block.output.dense.weight
                scores[layer] += (parameter * parameter.grad).abs().reshape(384, 6, 64).sum((0, 2))
            for layer, block in enumerate(mlps):
                fc1, bias, fc2 = block.fc1.weight, block.fc1.bias, block.fc2.weight
                mlp_scores[layer] += ((fc1 * fc1.grad).abs().sum(1) + (bias * bias.grad).abs()
                                      + (fc2 * fc2.grad).abs().sum(0))
        if (start // 4 + 1) % 15 == 0:
            print(f"Taylor importance processed {start + len(batch)} / 300 training images", flush=True)
    if any(not torch.isfinite(values).all() or (values.sum(dim=1) <= 0).any() for values in (scores, mlp_scores)):
        raise RuntimeError("Nonfinite or empty Taylor importance")
    retained = [sorted(sorted(range(6), key=lambda head: (-row[head], head))[:4]) for row in scores.tolist()]
    mlp_values = mlp_scores.tolist()
    retained_mlp = [sorted(sorted(range(MLP_WIDTH), key=lambda neuron: (-row[neuron], neuron))[:PRUNED_MLP_WIDTH])
                    for row in mlp_values]
    write_json(output, {"training_images": len(images), "calibration_images": images, "variant": shape["variant"],
                        "input_size": side, "head_importance": scores.tolist(), "retained_heads": retained,
                        "mlp_importance": mlp_values, "retained_mlp_neurons": retained_mlp})


def export_stage(weights: Path, dataset: dict, output: Path, listing: Path, tensors: Path, raw: Path,
                 side: int, smoke: bool, decoded: Path | None, variant: str | None = None,
                 specification: Path | None = None) -> None:
    sidecar = weights.parent / "pruning_spec.json"
    specification = specification or (sidecar if sidecar.is_file() else None)
    classes = dataset["classes"]
    shape = read_json(specification) if specification else None
    config, network = restore(weights, classes, shape, variant)
    if config.resolution != side:
        raise ValueError(f"Use --imgsz {config.resolution} to match the native checkpoint resolution")
    factory = RFDETRSmall if len(network.transformer.decoder.layers) == 3 else RFDETRMedium
    wrapper = factory(resolution=side, num_classes=len(classes), pretrain_weights=None, device="cpu")
    wrapper.model.model = network
    wrapper.model.class_names = classes
    wrapper.model_config = config
    export(weights, output, listing, tensors, raw, False, classes=dataset["classes"], side=side, model=wrapper,
           smoke=smoke, decoded=decoded)


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR training, physical pruning and checkpoint export.")
    commands = parser.add_subparsers(dest="command", required=True)
    make_spec = commands.add_parser("make-spec", help="Create the combined MLP and query pruning specification.")
    make_spec.add_argument("importance", type=Path)
    make_spec.add_argument("output", type=Path)
    for name in ("audit", "train", "importance", "export", "decode"):
        phase = commands.add_parser(name)
        if name != "decode":
            phase.add_argument("manifest", type=Path)
        if name in ("audit", "train", "importance", "export", "decode"):
            phase.add_argument("output", type=Path)
        if name in ("importance", "export"):
            phase.add_argument("weights", type=Path)
        if name in ("train", "importance", "export"):
            phase.add_argument("--variant", choices=tuple(DECODER_LAYERS))
        if name in ("train", "importance", "export"):
            phase.add_argument("--imgsz", type=int, default=640)
        if name == "train":
            phase.add_argument("--epochs", type=int, required=True)
            phase.add_argument("--workers", type=int, default=0)
            phase.add_argument("--spec", type=Path)
            phase.add_argument("--parent", type=Path)
            phase.add_argument("--pretrained", type=Path, help="Upstream checkpoint for baseline training.")
        if name in ("train", "export"):
            phase.add_argument("--smoke", action="store_true")
        if name in ("export", "decode"):
            phase.add_argument("listing", type=Path)
            phase.add_argument("raw", type=Path)
        if name == "export":
            phase.add_argument("tensors", type=Path)
            phase.add_argument("--decoded", type=Path)
            phase.add_argument("--spec", type=Path, help="Pruning specification for a custom checkpoint.")
        if name == "decode":
            phase.add_argument("meta", type=Path)
            phase.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    if args.command == "make-spec":
        ranking = read_json(args.importance)
        if ranking["training_images"] != 300 or len(ranking["retained_mlp_neurons"]) != 12:
            raise ValueError("Expected Taylor ranks from 300 training images and 12 backbone blocks")
        write_json(args.output, spec(100, 100, variant=ranking["variant"], mlp=ranking["retained_mlp_neurons"]))
        return
    torch.set_num_threads(4)
    if args.command == "decode":
        metadata = read_json(args.meta)
        decode_reference(args.raw, args.listing, metadata["queries"], args.output, classes=metadata["classes"],
                         num_select=metadata["num_select"], threshold=args.threshold)
        return
    dataset = read_json(args.manifest)
    if args.command == "audit":
        audit(dataset, args.output)
    elif args.command == "train":
        shape = normalized_spec(read_json(args.spec), args.variant) if args.spec else spec(variant=args.variant or "medium")
        train(dataset, args.output, shape["variant"], args.epochs, shape, args.parent, args.smoke,
              workers=args.workers, side=args.imgsz, pretrained=args.pretrained)
    elif args.command == "importance":
        importance(dataset, args.weights, args.output, args.variant, args.imgsz)
    else:
        export_stage(args.weights, dataset, args.output, args.listing, args.tensors, args.raw, args.imgsz, args.smoke,
                     args.decoded, args.variant, args.spec)


if __name__ == "__main__":
    main()
