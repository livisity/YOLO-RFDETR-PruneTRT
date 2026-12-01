from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "neu_det"
OUTPUTS = ROOT / "outputs"
MANIFEST = OUTPUTS / "data" / "manifest.json"
DATA_YAML = OUTPUTS / "data" / "neu_det.yaml"
DATA_REPO = "KeenForgeAI/NEU-DET-corrected"
DATA_REVISION = "cbb799e5e5b8198d6228d94778f835082e42883c"
SPLITS = {"train": 1437, "val": 180, "test": 180}
CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
MODELS = {"yolo11s": "raw", "yolo26s": "end2end"}
PRECISIONS = ("fp32", "fp16", "int8")
IMAGE_SIZE = 640
SCORE_FLOOR = 0.001
NMS_IOU = 0.65
MATCH_IOU = 0.5
DECODER_LAYERS = {"small": (0, 1, 2), "medium": (0, 1, 2, 3)}
MLP_WIDTH = 1536
PRUNED_MLP_WIDTH = 1024


def pruning_spec(queries=300, num_select=300, layers=None, heads=None, *, variant="medium", mlp=None) -> dict:
    return {"variant": variant, "queries": queries, "num_select": num_select,
            "decoder_indices": list(DECODER_LAYERS[variant] if layers is None else layers),
            "attention_head_indices": [list(range(6)) for _ in range(12)] if heads is None else heads,
            "mlp_neuron_indices": [list(range(MLP_WIDTH)) for _ in range(12)] if mlp is None else mlp}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def deployment_meta(head: str, size: int, classes, *, queries: int = 0, num_select: int = 300) -> dict:
    if not classes or len(set(classes)) != len(classes) or size < 1 or num_select < 1:
        raise ValueError("Invalid deployment shape, classes or candidate limit")
    return {"head": head, "input_size": size, "classes": list(classes), "num_classes": len(classes),
            "background_slot": len(classes) if head == "rfdetr" else -1,
            "queries": queries, "num_select": num_select}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)
