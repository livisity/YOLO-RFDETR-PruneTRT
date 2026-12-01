from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from common import OUTPUTS, ROOT, read_json, write_json

SOURCE = ROOT / "datasets" / "dspcbsd_plus"
ARCHIVE_MD5 = "508334b65bdaea7336f4c1b5d5a80a81"
DATA = OUTPUTS / "dspcbsd" / "data"
PCB_CLASSES = ("SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO")
COUNTS = {"train": 8208, "val": 1025, "test": 1026}


def extract(archive: ZipFile) -> None:
    marker = SOURCE / "archive.json"
    if marker.is_file() and read_json(marker)["md5"] == ARCHIVE_MD5:
        return
    if SOURCE.exists():
        raise RuntimeError(f"Unverified source already exists: {SOURCE}")
    members = []
    for entry in archive.infolist():
        parts = PurePosixPath(entry.filename).parts
        if entry.is_dir() or not parts:
            continue
        relevant = parts[0] == "Data_YOLO" or parts[:2] == ("Data_COCO", "annotations")
        if relevant:
            if len(parts) < 3 or ".." in parts or "\\" in entry.filename:
                raise ValueError(f"Invalid archive member {entry.filename}")
            members.append(entry)
    with TemporaryDirectory(dir=SOURCE.parent, prefix=".dspcbsd-") as directory:
        staging = Path(directory) / "source"
        archive.extractall(staging, members)
        write_json(staging / "archive.json", {"md5": ARCHIVE_MD5, "entries": len(members)})
        staging.rename(SOURCE)


def read_frames(source_split: str, archive: ZipFile, image_hashes: set) -> tuple[list, int]:
    coco_split = source_split + "2017"
    coco = read_json(SOURCE / "Data_COCO" / "annotations" / f"instances_{coco_split}.json")
    mapping = {row["id"]: row["name"] for row in coco["categories"]}
    if mapping != dict(enumerate(PCB_CLASSES, 1)):
        raise ValueError("Unexpected DsPCBSD+ COCO category IDs")
    labels = defaultdict(list)
    for box in coco["annotations"]:
        labels[box["image_id"]].append(box)
    frames = []
    clipped = 0
    for image in sorted(coco["images"], key=lambda row: row["file_name"]):
        name = image["file_name"]
        if Path(name).name != name:
            raise ValueError(f"Expected a plain image filename: {name}")
        width, height = image["width"], image["height"]
        source = SOURCE / "Data_YOLO" / "images" / source_split / name
        jpeg = source.read_bytes()
        if jpeg != archive.read(f"Data_COCO/{coco_split}/{name}"):
            raise ValueError(f"COCO and YOLO JPEGs differ for {name}")
        digest = hashlib.sha256(jpeg).digest()
        if digest in image_hashes:
            raise ValueError(f"Duplicate image {name}")
        image_hashes.add(digest)
        with Image.open(io.BytesIO(jpeg)) as decoded:
            if decoded.size != (width, height) or decoded.mode != "RGB":
                raise ValueError(f"Unexpected original image format {name}")
        text = SOURCE / "Data_YOLO" / "labels" / source_split / f"{source.stem}.txt"
        yolo = [tuple(float(item) for item in line.split())
                for line in text.read_text(encoding="utf-8").splitlines() if line.strip()]
        boxes = []
        for annotation in labels[image["id"]]:
            x, y, w, h = annotation["bbox"]
            label = annotation["category_id"] - 1
            original = (label, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            match = next((i for i, row in enumerate(yolo)
                          if len(row) == 5 and row[0] == label
                          and all(math.isclose(a, b, rel_tol=0, abs_tol=1e-7) for a, b in zip(row, original))), None)
            if match is None or w <= 0 or h <= 0:
                raise ValueError(f"COCO/YOLO annotation mismatch in {name}")
            yolo.pop(match)
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(width, x + w), min(height, y + h)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Empty clipped annotation in {name}")
            clipped += max(-x, -y, x + w - width, y + h - height) > 1e-5
            boxes.append([label, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                          (x2 - x1) / width, (y2 - y1) / height])
        if yolo or not boxes:
            raise ValueError(f"Unexpected unmatched label or empty crop: {name}")
        frames.append({"image": name, "width": width, "height": height, "boxes": boxes,
                       "official_split": source_split})
    return frames, clipped


def split_validation(frames: list) -> tuple[list, list]:
    strata = defaultdict(list)
    for frame in frames:
        strata[tuple(sorted({box[0] for box in frame["boxes"]}))].append(frame)
    random = Random(42)
    val, test, leftovers = [], [], []
    val_classes, test_classes = Counter(), Counter()
    for classes, group in sorted(strata.items()):
        random.shuffle(group)
        half = len(group) // 2
        val.extend(group[:half])
        test.extend(group[half:2 * half])
        for label in classes:
            val_classes[label] += half
            test_classes[label] += half
        if len(group) % 2:
            leftovers.append((classes, group[-1]))
    random.shuffle(leftovers)
    for classes, frame in leftovers:
        balance = sum(val_classes[label] - test_classes[label] for label in classes)
        if len(val) == COUNTS["val"] or (len(test) < COUNTS["test"] and (balance > 0 or (balance == 0 and len(val) > len(test)))):
            test.append(frame)
            test_classes.update(classes)
        else:
            val.append(frame)
            val_classes.update(classes)
    return sorted(val, key=lambda f: f["image"]), sorted(test, key=lambda f: f["image"])


def summarize(frames: list) -> dict:
    boxes, positives, sizes = Counter(), Counter(), Counter()
    mixed = multiple = 0
    for frame in frames:
        classes = Counter(PCB_CLASSES[box[0]] for box in frame["boxes"])
        boxes.update(classes)
        positives.update(classes.keys())
        mixed += len(classes) > 1
        multiple += len(frame["boxes"]) > 1
        sizes[f'{frame["width"]}x{frame["height"]}'] += 1
    if set(boxes) != set(PCB_CLASSES):
        raise ValueError("Every split must cover all nine classes")
    return {"images": len(frames), "boxes": sum(boxes.values()), "class_boxes": boxes, "positive_images": positives,
            "mixed_class_images": mixed, "multi_instance_images": multiple, "dimensions": sizes}


def prepare(archive_path: Path) -> None:
    manifest = DATA / "manifest.json"
    if manifest.is_file():
        existing = read_json(manifest)
        if existing["revision"] != ARCHIVE_MD5 or existing["counts"] != COUNTS:
            raise ValueError("Existing frozen DsPCBSD+ split differs from the plan")
        print(f"Using frozen split at {manifest}", flush=True)
        return
    with archive_path.open("rb") as stream:
        digest = hashlib.md5()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_MD5:
        raise ValueError("DsPCBSD+ release archive MD5 mismatch")
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        extract(archive)
        hashes = set()
        train, clipped_train = read_frames("train", archive, hashes)
        original_val, clipped_val = read_frames("val", archive, hashes)
    val, test = split_validation(original_val)
    splits = {"train": train, "val": val, "test": test}
    if {key: len(rows) for key, rows in splits.items()} != COUNTS:
        raise ValueError("Incorrect frozen split sizes")
    filenames = [frame["image"] for rows in splits.values() for frame in rows]
    if len(set(filenames)) != len(filenames) or sum(len(f["boxes"]) for rows in splits.values() for f in rows) != 20276:
        raise ValueError("Duplicate filename, lost image or lost annotation")
    summary = {split: summarize(rows) for split, rows in splits.items()}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA.parent, prefix=".data-") as directory:
        staging = Path(directory) / "data"
        for split, rows in splits.items():
            image_dir = staging / "images" / split
            label_dir = staging / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            for frame in rows:
                name = frame["image"]
                (image_dir / name).symlink_to(SOURCE / "Data_YOLO" / "images" / frame["official_split"] / name)
                (label_dir / (Path(name).stem + ".txt")).write_text(
                    "".join(f"{label} {x:.12f} {y:.12f} {w:.12f} {h:.12f}\n" for label, x, y, w, h in frame["boxes"]),
                    encoding="utf-8")
                frame["image"] = f"images/{split}/{name}"
            (staging / f"{split}.txt").write_text(
                "".join(f"{DATA / frame['image']}\n" for frame in rows), encoding="utf-8")
        write_json(staging / "data.yaml", {"path": str(DATA), **{split: f"images/{split}" for split in splits},
                                           "nc": len(PCB_CLASSES), "names": PCB_CLASSES})
        write_json(staging / "split_audit.json", {"revision": ARCHIVE_MD5, "seed": 42, "splits": summary,
                   "split_policy": "Official train retained, official val stratified by complete label set",
                   "byte_duplicate_images": 0, "clipped_boxes": clipped_train + clipped_val})
        write_json(staging / "manifest.json", {"repository": "DsPCBSD+", "dataset_root": str(DATA),
                   "revision": ARCHIVE_MD5, "classes": PCB_CLASSES, "counts": COUNTS, "splits": splits})
        staging.rename(DATA)
    print(f"Frozen DsPCBSD+ splits {COUNTS}, clipped {clipped_train + clipped_val} boundary boxes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the frozen DsPCBSD+ train, validation and test splits.")
    parser.add_argument("--archive", type=Path, default=ROOT / "datasets" / "DsPCBSD+.zip",
                        help="Official DsPCBSD+ ZIP archive.")
    prepare(parser.parse_args().archive)
