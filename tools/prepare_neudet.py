from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from PIL import Image
import yaml

from common import CLASSES, DATA_REPO, DATA_REVISION, DATA_YAML, DATASET, MANIFEST, SPLITS, write_json


def download() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=DATA_REPO,
        repo_type="dataset",
        revision=DATA_REVISION,
        local_dir=DATASET.resolve(),
        allow_patterns=["images/*", "labels/*", "ImageSets/*", "classes.txt", "data.yaml", "LICENSE", "README.md"],
        max_workers=12,
    )


def parse_label(path: Path) -> list:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        label, *coordinates = line.split()
        cls = int(label)
        values = [float(value) for value in coordinates]
        if len(values) != 4 or not 0 <= cls < len(CLASSES):
            raise ValueError(f"Invalid class or box in {path}")
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite coordinate in {path}")
        x, y, w, h = values
        if w <= 0 or h <= 0 or min(x - w / 2, y - h / 2) < -1e-5 or max(x + w / 2, y + h / 2) > 1 + 1e-5:
            raise ValueError(f"Out-of-bounds label in {path}: {line}")
        boxes.append([cls, *values])
    if not boxes:
        raise ValueError(f"No defect annotations in {path}")
    return boxes


def prepare() -> None:
    data_root = DATASET.resolve(strict=True)
    source_yaml = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))
    source_names = source_yaml["names"]
    if isinstance(source_names, dict):
        source_names = [source_names[index] for index in range(len(CLASSES))]
    if tuple(source_names) != CLASSES:
        raise ValueError(f"Unexpected upstream class order: {source_names}")

    splits = {}
    all_stems = set()
    for split, count in SPLITS.items():
        images = sorted((data_root / "images" / split).glob("*.jpg"))
        label_root = data_root / "labels" / split
        stems = {image.stem for image in images}
        labels = {label.stem for label in label_root.glob("*.txt")}
        official = {
            Path(line.strip()).stem
            for line in (data_root / "ImageSets" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if len(stems) != count or stems != labels or stems != official or stems & all_stems:
            raise ValueError(
                f"Unexpected {split} membership: {len(stems)} images, {len(labels)} label files, "
                f"{len(official)} split entries, {len(stems & all_stems)} duplicates"
            )
        all_stems.update(stems)
        rows = []
        for image in images:
            label = label_root / f"{image.stem}.txt"
            with Image.open(image) as source:
                image_mode = source.mode
                if source.size != (200, 200) or image_mode not in {"L", "RGB"}:
                    raise ValueError(f"Unexpected image layout in {image}: {source.size}, {source.mode}")
            boxes = parse_label(label)
            rows.append({
                "image": image.relative_to(data_root).as_posix(),
                "label": label.relative_to(data_root).as_posix(),
                "width": 200,
                "height": 200,
                "encoded_mode": image_mode,
                "boxes": boxes,
            })
        splits[split] = rows

    rng = random.Random(42)
    calibration = []
    for name in CLASSES:
        group = [row["image"] for row in splits["train"] if Path(row["image"]).stem.rsplit("_", 1)[0] == name]
        calibration.extend(rng.sample(group, 50))
    calibration.sort()
    if len(set(calibration)) != 300:
        raise ValueError("Calibration images must be unique")
    write_json(MANIFEST, {
        "repository": DATA_REPO,
        "revision": DATA_REVISION,
        "dataset_root": str(data_root),
        "classes": CLASSES,
        "splits": splits,
        "calibration_images": calibration,
    })
    DATA_YAML.write_text(yaml.safe_dump({
        "path": str(data_root),
        **{split: f"images/{split}" for split in SPLITS},
        "names": dict(enumerate(CLASSES)),
    }, sort_keys=False), encoding="utf-8")
    for split, rows in splits.items():
        (MANIFEST.parent / f"{split}.txt").write_text(
            "".join(f"{data_root / row['image']}\n" for row in rows), encoding="utf-8"
        )
    (MANIFEST.parent / "calibration.txt").write_text("\n".join(calibration) + "\n", encoding="utf-8")
    print(f"{DATA_REPO}@{DATA_REVISION} {SPLITS}, calibration={len(calibration)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the published NEU-DET-corrected split.")
    parser.add_argument("--download", action="store_true", help="Download the pinned Hugging Face revision first.")
    if parser.parse_args().download:
        download()
    prepare()
