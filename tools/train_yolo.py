from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from time import monotonic

from common import DATA_YAML, IMAGE_SIZE, MODELS, OUTPUTS, ROOT, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO detector on a prepared dataset.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--nbs", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--optimizer", choices=("AdamW",))
    parser.add_argument("--lr0", type=float)
    args = parser.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data import build_dataloader
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    class UnpinnedDetectionTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            with torch_distributed_zero_first(rank):
                dataset = self.build_dataset(dataset_path, mode, batch_size)
            shuffle = mode == "train"
            if shuffle and dataset.rect and not (dataset.batch_shapes == dataset.batch_shapes[0]).all():
                LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
                shuffle = False
            return build_dataloader(
                dataset,
                batch=batch_size,
                workers=self.args.workers,
                shuffle=shuffle,
                rank=rank,
                drop_last=self.args.compile and mode == "train",
                pin_memory=False,
                device=self.device,
            )

    directory = (args.output or OUTPUTS / "training" / args.model).resolve()
    marker = directory / "training.json"
    best = directory / "weights" / "best.pt"
    if marker.is_file() and best.is_file():
        recorded = read_json(marker)
        expected = {"data": str(args.data.resolve()), "imgsz": args.imgsz, "nbs": args.nbs, "workers": args.workers}
        expected.update({key: value for key, value in (("optimizer", args.optimizer), ("lr0", args.lr0)) if value is not None})
        if (recorded["epochs"] == args.epochs and recorded["batch"] == args.batch
                and all(recorded["options"].get(key) == value for key, value in expected.items())):
            print(f"Using completed training at {best}")
            return
        raise RuntimeError(f"Existing trained model uses different epochs or batch size: {marker}")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires one visible CUDA device")

    pretrained = str(args.weights.resolve(strict=True)) if args.weights else f"{args.model}.pt"
    options = dict(
        data=str(args.data.resolve(strict=True)),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=42,
        deterministic=True,
        close_mosaic=min(10, args.epochs),
        patience=args.epochs,
        workers=args.workers,
        amp=True,
        device=0,
        project=str(directory.parent),
        name=directory.name,
        exist_ok=True,
        plots=False,
    )
    if args.nbs is not None:
        options["nbs"] = args.nbs
    if args.optimizer is not None:
        options["optimizer"] = args.optimizer
    if args.lr0 is not None:
        options["lr0"] = args.lr0
    if MODELS[args.model] == "end2end":
        options["nms"] = False

    started = monotonic()
    previous = directory / "weights" / "last.pt"
    results = directory / "results.csv"
    rows = []
    if results.is_file():
        with results.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    if len(rows) < args.epochs or not best.is_file():
        resumed = previous.is_file() and len(rows) < args.epochs
        model = YOLO(str(previous) if resumed else pretrained)
        if resumed and args.optimizer is not None and model.ckpt["train_args"].get("optimizer") != args.optimizer:
            raise RuntimeError(f"Checkpoint optimizer differs from {args.optimizer}: {previous}")
        updates_path = directory / "optimizer_updates.json"
        updates = read_json(updates_path) if updates_path.is_file() else {}
        updates_this_epoch = 0

        def count_update(*_):
            nonlocal updates_this_epoch
            updates_this_epoch += 1

        def attach_counter(trainer):
            if trainer.train_loader.num_workers != args.workers:
                raise RuntimeError("YOLO DataLoader worker count differs from the requested configuration")
            if args.workers:
                loaders = (trainer.train_loader, trainer.test_loader)
                if any(loader.pin_memory or loader.num_workers != args.workers for loader in loaders):
                    raise RuntimeError("YOLO train and validation require unpinned loaders with the requested workers")
                print(f"YOLO train and validation loaders: workers={args.workers}, pin_memory=False", flush=True)
            if args.nbs is not None and trainer.accumulate != 1:
                raise RuntimeError("Expected exactly one batch per optimizer update")
            if args.nbs is not None:
                trainer.optimizer.register_step_post_hook(count_update)

        def record_updates(trainer):
            nonlocal updates_this_epoch
            updates[str(trainer.epoch + 1)] = updates_this_epoch
            write_json(updates_path, updates)
            updates_this_epoch = 0

        model.add_callback("on_train_start", attach_counter)
        if args.nbs is not None:
            model.add_callback("on_train_epoch_end", record_updates)
        trainer = UnpinnedDetectionTrainer if args.workers else None
        if resumed:
            model.train(trainer=trainer, resume=True, device=0, workers=args.workers)
        else:
            model.train(trainer=trainer, **options)
    if not best.is_file() or not results.is_file():
        raise RuntimeError("Ultralytics did not produce a best checkpoint and training history")
    with results.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != args.epochs:
        raise RuntimeError(f"Expected {args.epochs} training epochs, found {len(rows)}")
    optimizer_updates = None
    if args.nbs is not None:
        counts = read_json(directory / "optimizer_updates.json")
        if set(map(int, counts)) != set(range(1, args.epochs + 1)) or not all(value > 0 for value in counts.values()):
            raise RuntimeError("Optimizer update counts are missing from the training history")
        optimizer_updates = sum(counts.values())
    elapsed = monotonic() - started
    last_epoch = {key.strip(): value for key, value in rows[-1].items()}
    write_json(marker, {
        "model": args.model,
        "head": MODELS[args.model],
        "epochs": args.epochs,
        "batch": args.batch,
        "options": options,
        "weights": str(best.relative_to(ROOT)),
        "pretrained": pretrained.name,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "training_history_time_s": float(last_epoch["time"]) if "time" in last_epoch else None,
        "invocation_wall_seconds": elapsed,
        "optimizer_updates": optimizer_updates,
    })


if __name__ == "__main__":
    main()
