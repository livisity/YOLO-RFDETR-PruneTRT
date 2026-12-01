from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import CLASSES, MATCH_IOU, SCORE_FLOOR, read_json, write_json


@dataclass(frozen=True)
class Box:
    label: int
    xyxy: tuple[float, float, float, float]
    score: float = 1.0

    @property
    def xywh(self) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.xyxy
        return x1, y1, x2 - x1, y2 - y1


def ground_truth(frames: list) -> list[list[Box]]:
    result = []
    for frame in frames:
        width, height = frame["width"], frame["height"]
        result.append([
            Box(label, ((x - w / 2) * width, (y - h / 2) * height,
                        (x + w / 2) * width, (y + h / 2) * height))
            for label, x, y, w, h in frame["boxes"]
        ])
    return result


def read_detections(file: Path, frames: list, classes=CLASSES) -> list[list[Box]]:
    detections = [[] for _ in frames]
    with file.open(encoding="utf-8", newline="") as stream:
        for image, label, score, x1, y1, x2, y2 in csv.reader(stream, delimiter="\t"):
            item, cls = int(image), int(label)
            coords = tuple(map(float, [x1, y1, x2, y2]))
            prob = float(score)
            if not 0 <= item < len(frames) or not 0 <= cls < len(classes) or not 0 <= prob <= 1:
                raise ValueError(f"Invalid detection index, label, or probability in {file}")
            if (not all(math.isfinite(value) for value in coords)
                or not 0 <= coords[0] < coords[2] <= frames[item]["width"]
                or not 0 <= coords[1] < coords[3] <= frames[item]["height"]):
                raise ValueError(f"Invalid detection coordinates in {file}: {coords}")
            detections[item].append(Box(cls, coords, float(np.float32(prob))))
    return detections


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return intersection / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection)


def match_image(truth: list[Box], detections: list[Box], threshold: float):
    remaining = set(range(len(truth)))
    results = []
    for box in sorted(detections, key=lambda detection: detection.score, reverse=True):
        if box.score < threshold:
            break
        best = max(
            ((iou(box, gt), -index) for index, gt in enumerate(truth) if index in remaining and gt.label == box.label),
            default=(0.0, 0),
        )
        match = -best[1] if best[0] >= MATCH_IOU else None
        if match is not None:
            remaining.remove(match)
        results.append((box, match))
    return results, sorted(remaining)


def choose_threshold(truth: list[list[Box]], detections: list[list[Box]]) -> dict:
    candidates = []
    expected = sum(map(len, truth))
    for boxes, predicted in zip(truth, detections):
        candidates.extend((box.score, match is not None) for box, match in match_image(boxes, predicted, SCORE_FLOOR)[0])
    candidates.sort(key=lambda entry: entry[0], reverse=True)
    best = {"threshold": 1.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    predicted = matched = 0
    for score, group in itertools.groupby(candidates, key=lambda entry: entry[0]):
        for _, hit in group:
            predicted += 1
            matched += hit
        f1 = 2 * matched / (expected + predicted)
        if f1 > best["f1"]:
            best = {"threshold": score, "f1": f1, "precision": matched / predicted, "recall": matched / expected}
    return {**best, "split": "val", "selection": "maximize micro F1 at IoU 0.50, ties prefer the higher threshold"}


def choose_fp_budget_threshold(truth: list[list[Box]], detections: list[list[Box]], budget: float = 0.50) -> dict:
    if not truth or len(truth) != len(detections):
        raise ValueError("FP budget requires paired validation images and predictions")
    false_scores = sorted((box.score for boxes, predicted in zip(truth, detections)
                           for box, match in match_image(boxes, predicted, SCORE_FLOOR)[0] if match is None),
                          reverse=True)
    allowed = math.floor(budget * len(truth))
    threshold = float(np.float32(SCORE_FLOOR))
    if len(false_scores) > allowed:
        # The runner uses an inclusive float32 threshold. Drop the entire tie.
        threshold = float(np.nextafter(np.float32(false_scores[allowed]), np.float32(np.inf)))
    return {"threshold": threshold, "budget_fp_per_image": budget, "split": "val",
            "selection": "lowest inclusive score threshold within the FP-per-image budget at IoU 0.50"}


def operating_point(truth: list[list[Box]], detections: list[list[Box]], threshold: float, classes=CLASSES) -> dict:
    per_class = [{"gt": 0, "tp": 0, "fp": 0, "fn": 0} for _ in classes]
    per_size = {area: {"gt": 0, "tp": 0} for area in ("small", "medium", "large")}
    for boxes, predicted in zip(truth, detections):
        results, missed = match_image(boxes, predicted, threshold)
        for box in boxes:
            per_class[box.label]["gt"] += 1
            _, _, width, height = box.xywh
            area = width * height
            size = per_size["small" if area < 32**2 else "medium" if area < 96**2 else "large"]
            size["gt"] += 1
        for box, match in results:
            per_class[box.label]["fp" if match is None else "tp"] += 1
            if match is not None:
                _, _, width, height = boxes[match].xywh
                area = width * height
                per_size["small" if area < 32**2 else "medium" if area < 96**2 else "large"]["tp"] += 1
        for index in missed:
            per_class[boxes[index].label]["fn"] += 1
    for row in per_class:
        row["recall"] = row["tp"] / row["gt"] if row["gt"] else None
    tp, fp, fn = (sum(row[key] for row in per_class) for key in ("tp", "fp", "fn"))
    return {
        "threshold": threshold,
        "match_iou": MATCH_IOU,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_boxes_per_image": fp / len(truth),
        "per_class": dict(zip(classes, per_class)),
        "per_size": {name: {**size, "recall": size["tp"] / size["gt"] if size["gt"] else None}
                     for name, size in per_size.items()},
    }


def coco_ap(frames: list, truth: list[list[Box]], detections: list[list[Box]], classes=CLASSES) -> dict:
    images = [
        {"id": index, "file_name": frame["image"], "height": frame["height"], "width": frame["width"]}
        for index, frame in enumerate(frames, 1)
    ]
    categories = [{"id": index, "name": name} for index, name in enumerate(classes, 1)]
    labels = []
    for image, boxes in enumerate(truth, 1):
        for box in boxes:
            x, y, width, height = box.xywh
            labels.append({
                "id": len(labels) + 1, "image_id": image, "category_id": box.label + 1,
                "bbox": [x, y, width, height], "area": width * height, "iscrowd": 0,
            })
    results = [
        {"image_id": image, "category_id": box.label + 1, "bbox": list(box.xywh), "score": box.score}
        for image, boxes in enumerate(detections, 1) for box in boxes if box.score >= SCORE_FLOOR
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        reference = COCO()
        reference.dataset = {"images": images, "annotations": labels, "categories": categories, "info": {}}
        reference.createIndex()
        if results:
            prediction = reference.loadRes(results)
        else:
            prediction = COCO()
            prediction.dataset = {"images": images, "annotations": [], "categories": categories}
            prediction.createIndex()
        evaluator = COCOeval(reference, prediction, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()

    # [IoU, recall sample, category, area, maxDets]
    values = evaluator.eval["precision"][:, :, :, 0, -1]

    def mean_valid(array) -> float | None:
        populated = array[array >= 0]
        return float(np.mean(populated)) if populated.size else None

    return {
        "map50": mean_valid(values[0]),
        "map50_95": mean_valid(values),
        "score_floor": SCORE_FLOOR,
        "coco_max_dets": evaluator.params.maxDets[-1],
        "ap_by_size": {name: mean_valid(evaluator.eval["precision"][:, :, :, index, -1])
                       for index, name in enumerate(evaluator.params.areaRngLbl) if name != "all"},
        "per_class": {
            name: {"ap50": mean_valid(values[0, :, index]), "ap50_95": mean_valid(values[:, :, index])}
            for index, name in enumerate(classes)
        },
    }


def split_quality(frames, truth, detections, classes, thresholds):
    result = {
        "accuracy": coco_ap(frames, truth, detections, classes),
        "operating": operating_point(truth, detections, thresholds["f1"], classes),
        "budget_operating": operating_point(truth, detections, thresholds["fp_budget"], classes),
    }
    mixed = [i for i, boxes in enumerate(truth) if len({box.label for box in boxes}) > 1]
    if mixed:
        result["mixed"] = {
            "images": len(mixed),
            "accuracy": coco_ap([frames[i] for i in mixed], [truth[i] for i in mixed],
                                [detections[i] for i in mixed], classes),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Write image lists and evaluate original-pixel detections.")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Write a C++ runner image list in manifest order.")
    listing.add_argument("manifest", type=Path)
    listing.add_argument("split", choices=("train", "val", "test", "calibration"))
    listing.add_argument("output", type=Path)
    listing.add_argument("--sample", type=int, help="Take this many evenly spaced images from the split.")
    score = commands.add_parser("score", help="Evaluate FP32 validation and test detections.")
    score.add_argument("manifest", type=Path)
    score.add_argument("validation_tsv", type=Path)
    score.add_argument("test_tsv", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    dataset = read_json(args.manifest)
    if args.command == "list":
        names = dataset["calibration_images"] if args.split == "calibration" else [
            frame["image"] for frame in dataset["splits"][args.split]
        ]
        if args.sample is not None:
            if not 1 <= args.sample <= len(names):
                parser.error("--sample must be within the size of the selected split")
            names = [names[i * len(names) // args.sample] for i in range(args.sample)]
        root = Path(dataset["dataset_root"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(f"{root / name}\n" for name in names), encoding="utf-8")
        return
    val, test = (dataset["splits"][split] for split in ("val", "test"))
    classes = dataset["classes"]
    val_truth, test_truth = ground_truth(val), ground_truth(test)
    val_predictions = read_detections(args.validation_tsv, val, classes)
    test_predictions = read_detections(args.test_tsv, test, classes)
    thresholds = {
        "f1": choose_threshold(val_truth, val_predictions)["threshold"],
        "fp_budget": choose_fp_budget_threshold(val_truth, val_predictions)["threshold"],
    }
    write_json(args.output, {
        "thresholds": thresholds,
        "validation_fp32": split_quality(val, val_truth, val_predictions, classes, thresholds),
        "test": split_quality(test, test_truth, test_predictions, classes, thresholds),
    })


if __name__ == "__main__":
    main()
