"""Render the public benchmark figures and annotated test images."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

from common import ROOT, read_json


DATASETS = (("dspcbsd", "DsPCBSD+"), ("neudet", "NEU-DET"))
INK = "#17243B"
MUTED = "#52627A"
EDGE = "#D8E0EF"
PAPER = "#F7F9FE"
PURPLE = "#6545D7"
TEAL = "#007C6B"
GOLD = "#A95214"
COLORS = {
    "YOLO11s": "#486487",
    "YOLO26s": "#2866B4",
    "YOLO26s (one-to-one)": "#2866B4",
    "YOLO26s (one-to-many)": GOLD,
    "RF-DETR-Small": TEAL,
    "RF-DETR-Medium": PURPLE,
}
COLS = (
    ("YOLO11s", ()),
    ("YOLO26s (one-to-one)", ("YOLO26s", "(one-to-one)")),
    ("RF-DETR-Small", ()),
    ("RF-DETR-Small (Pruned)", ("RF-DETR-Small", "(Pruned)")),
    ("RF-DETR-Medium (Pruned)", ("RF-DETR-Medium", "(Pruned)")),
)
INT8_COLS = (
    ("yolo11s_fp16", ("YOLO11s (DFL)", "FP16")),
    ("yolo11s_int8", ("YOLO11s (DFL)", "Explicit Q/DQ INT8")),
    ("yolo26s_fp16", ("YOLO26s (DFL-free)", "FP16")),
    ("yolo26s_int8", ("YOLO26s (DFL-free)", "Explicit Q/DQ INT8")),
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def figure(size, title, subtitle, left=0.067):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(left, 0.949, title, color=INK, fontsize=23, weight="bold", va="top")
    fig.text(left, 0.876, subtitle, color=MUTED, fontsize=11, va="top")
    return fig


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E4EAF4", linewidth=0.9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(EDGE)
    axis.tick_params(axis="both", labelcolor=MUTED, color=EDGE, labelsize=10, length=3)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)


def save_svg(fig, path, title):
    output = StringIO()
    fig.savefig(output, format="svg", metadata={"Title": title, "Date": None})
    path.write_text("\n".join(line.rstrip() for line in output.getvalue().splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


def pareto(tables, path):
    title = "Accuracy vs. TensorRT latency"
    fig = figure((12.8, 6.15), title, "Native input sizes  •  TensorRT FP16  •  RTX 3090, batch 1")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.067, right=0.975, bottom=0.25, top=0.78, wspace=0.23)
    for axis, (key, name) in zip(axes, DATASETS, strict=True):
        style_axis(axis)
        axis.set_title(name, loc="left", color=INK, weight="bold", pad=13, fontsize=15)
        axis.set_xlabel("Pure engine p50 latency (ms)", labelpad=8)
        axis.set_ylabel("Test COCO mAP50:95 (%)", labelpad=8)
        points = {row["model"]: (float(row["engine_p50_ms"]), float(row["test_map50_95_pct"]),
                                 float(row["parameters"]) / 1e6) for row in tables[key]}
        frontier = []
        for x, y, _ in sorted(points.values()):
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
        axis.plot(*zip(*frontier), color="#A8B5C9", linewidth=1.2, linestyle=(0, (3, 4)), zorder=1)
        for model in ("RF-DETR-Small", "RF-DETR-Medium"):
            start, end = points[model][:2], points[model + " (Pruned)"][:2]
            axis.annotate("", xy=end, xytext=start,
                          arrowprops={"arrowstyle": "-|>", "color": COLORS[model], "linewidth": 1.65,
                                      "shrinkA": 8.0, "shrinkB": 8.5}, zorder=2)
        for model, (x, y, parameters) in points.items():
            pruned = model.endswith(" (Pruned)")
            color = COLORS[model.removesuffix(" (Pruned)")]
            axis.scatter(x, y, s=parameters * 4.4, edgecolors=color,
                         facecolors="white" if pruned else color, linewidth=1.8, zorder=3)
        axis.set_xlim(1.57, 2.88)
        minimum, maximum = min(point[1] for point in points.values()), max(point[1] for point in points.values())
        axis.set_ylim(minimum - 0.68, maximum + 0.72)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    names = ("YOLO11s", "YOLO26s (one-to-one)", "YOLO26s (one-to-many)", "RF-DETR-Small", "RF-DETR-Medium")
    handles = [Line2D([], [], marker="o", color=COLORS[name], linestyle="none", label=name, markersize=7)
               for name in names]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.116), ncols=5, frameon=False,
               labelcolor=INK, fontsize=10, handletextpad=0.35, columnspacing=1.6)
    fig.text(0.52, 0.057, "Circle area = parameter count  •  Hollow = pruned  •  Dashed = Pareto frontier",
             ha="center", color=MUTED, fontsize=10)
    save_svg(fig, path, title)


def convergence(rows, path):
    title = "Validation convergence"
    fig = figure((12.8, 6.8), title,
                 "Four baseline detectors at their native training resolutions")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.067, right=0.975, bottom=0.322, top=0.788, wspace=0.23)
    names = ("YOLO11s", "YOLO26s", "RF-DETR-Small", "RF-DETR-Medium")
    for axis, (key, dataset), limit in zip(axes, DATASETS, (50, 100), strict=True):
        style_axis(axis)
        axis.set_title(dataset, loc="left", color=INK, weight="bold", pad=13, fontsize=15)
        axis.set_xlabel("Training epoch", labelpad=8)
        axis.set_ylabel("Validation mAP50:95 (%)", labelpad=8)
        best_ref = []
        for name in names:
            series = [row for row in rows if row["dataset"] == dataset and row["model"] == name]
            if not series:
                raise ValueError(f"No training history for {dataset} / {name}")
            epochs = [int(row["epoch"]) for row in series]
            scores = [float(row["plotted_map50_95_pct"]) for row in series]
            best, = [i for i, row in enumerate(series) if row["best_checkpoint"] == "true"]
            best_ref.append(float(series[best]["fp32_cocoeval_maxdets100_map50_95_pct"]))
            color = COLORS[name]
            axis.plot(epochs, scores, color=color, linewidth=1.7)
            axis.plot(epochs[best], scores[best], marker="*", markersize=12, markeredgecolor="white",
                      markeredgewidth=0.6, color=color, zorder=5)
        axis.set_xlim(0, limit + 1)
        axis.set_xticks(list(range(0, limit + 1, limit // 5)))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for index, value in enumerate(best_ref):
            axis.text(0.02 + index * 0.255, -0.282, f"{value:.2f}%",
                      transform=axis.transAxes, color=COLORS[names[index]], fontsize=10, weight="bold")
        axis.text(0.02, -0.232, "Best checkpoint FP32 COCOeval (maxDets=100)",
                  transform=axis.transAxes, color=MUTED, fontsize=9.2)
    handles = [Line2D([], [], color=COLORS[name], label=f"{name} ({side})", linewidth=2)
               for name, side in zip(names, (640, 640, 512, 576), strict=True)]
    handles.append(Line2D([], [], color=MUTED, marker="*", markersize=10, linestyle="none", label="Best checkpoint"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.105), ncols=5, frameon=False,
               labelcolor=INK, fontsize=10, handletextpad=0.45, columnspacing=1.45)
    fig.text(0.52, 0.047, "YOLO peaks use the FP32 scale. RF-DETR curves use logged EMA COCO AP (maxDets=500).",
             ha="center", color=MUTED, fontsize=10)
    save_svg(fig, path, title)


def compression(tables, path):
    title = "What physical pruning saves"
    fig = figure((12.8, 8.4), title, "Baseline and pruned RF-DETR checkpoints  •  RTX 3090, batch 1")
    metric_specs = (("Parameters (M)", "parameters", 1e6, 2), ("FP16 engine size (MiB)", "fp16_engine_bytes", 2**20, 2),
                    ("Pure engine p50 (ms)", "engine_p50_ms", 1, 3))
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.067, right=0.977, bottom=0.117, top=0.77, hspace=0.78, wspace=0.32)
    for (key, dataset), plot_row in zip(DATASETS, axes, strict=True):
        top = plot_row[0].get_position().y1
        fig.text(0.067, top + 0.055, dataset, fontsize=15, color=INK, weight="bold")
        by_model = {row["model"]: row for row in tables[key]}
        for axis, (label, col, unit, digits) in zip(plot_row, metric_specs, strict=True):
            style_axis(axis)
            axis.set_title(label, fontsize=11, weight="bold", color=INK, pad=10)
            original = [float(by_model["RF-DETR-" + variant][col]) / unit for variant in ("Small", "Medium")]
            pruned = [float(by_model["RF-DETR-" + variant + " (Pruned)"][col]) / unit
                      for variant in ("Small", "Medium")]
            y_max = max(original)
            axis.set_ylim(0, y_max * 1.36)
            axis.set_xlim(-0.64, 1.64)
            axis.set_xticks([0, 1], ("Small", "Medium"))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            offset = 0.185
            first = axis.bar([-offset, 1 - offset], original, width=0.33, color="#A9B9D1", zorder=3)
            second = axis.bar([offset, 1 + offset], pruned, width=0.33, color=PURPLE, zorder=3)
            for bars in (first, second):
                axis.bar_label(bars, fmt=f"%.{digits}f", padding=3, fontsize=8.7, color=INK)
            for i, (before, after) in enumerate(zip(original, pruned, strict=True)):
                change = 100 * (after / before - 1)
                axis.text(i, before + 0.16 * y_max, f"{change:.1f}%", ha="center",
                          color=PURPLE, fontsize=10.4, weight="bold")
    fig.legend(handles=[Patch(color="#A9B9D1", label="Baseline"), Patch(color=PURPLE, label="Pruned")],
               loc="center", bbox_to_anchor=(0.52, 0.049), ncols=2, frameon=False, labelcolor=INK, fontsize=10)
    save_svg(fig, path, title)


def workflow(tables, path):
    shapes = {}
    for table in tables.values():
        for row in table:
            if not row["mlp_hidden_width"]:
                continue
            model = row["model"]
            shape = tuple(int(row[key]) for key in ("mlp_hidden_width", "queries_per_group", "decode_top_k",
                                                   "backbone_blocks", "attention_heads_per_block", "decoder_layers"))
            previous = shapes.setdefault(model, shape)
            if previous != shape:
                raise ValueError(f"Different pruning structures across datasets for {model}")
    width, queries, _, blocks, heads, small_depth = shapes["RF-DETR-Small"]
    trimmed, retained, top_k, _, _, _ = shapes["RF-DETR-Small (Pruned)"]
    medium_depth = shapes["RF-DETR-Medium"][-1]

    # The small matrices show representative rows and columns at a readable scale.
    def blocks_svg(x, y, horizontal, kept):
        return "".join(
            f'<rect x="{x + (i * 32 if horizontal else 0)}" y="{y + (0 if horizontal else i * 8)}" '
            f'width="{28 if horizontal else 142}" height="{26 if horizontal else 6}" rx="2" '
            f'fill="{PURPLE if keep else "#DDE3F0"}"/>'
            for i, keep in enumerate(kept)
        )

    rows = blocks_svg(74, 389, False, (1, 0, 1, 1, 0, 1))
    cols = blocks_svg(354, 392, True, (1, 0, 1, 1, 0, 1))
    query = blocks_svg(920, 378, True, (1, 1, 0, 0, 0, 0))
    anchor = blocks_svg(920, 420, True, (1, 1, 0, 0, 0, 0))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" role="img" aria-labelledby="title desc">
  <title id="title">How RF-DETR is physically pruned</title>
  <desc id="desc">The best EMA checkpoint supplies weights for Taylor-ranked DINOv2 MLP channel slicing and per-group GroupDETR query slicing. The smaller model is fine-tuned and exported to TensorRT.</desc>
  <defs>
    <marker id="arrow" markerWidth="9" markerHeight="9" refX="7.5" refY="4.5" orient="auto" markerUnits="userSpaceOnUse">
      <path d="M1 1 L7.5 4.5 L1 8" fill="none" stroke="#7D8AA5" stroke-width="1.5"/>
    </marker>
  </defs>
  <style>
    text {{font-family:"DejaVu Sans",Arial,sans-serif;fill:{INK}}}
    .title {{font-size:32px;font-weight:700}}
    .sub {{font-size:17px;fill:{MUTED}}}
    .header {{font-size:22px;font-weight:700}}
    .body {{font-size:17px;fill:{MUTED}}}
    .metric {{font-size:22px;font-weight:700;fill:{PURPLE}}}
    .label {{font-size:16px;font-weight:700}}
    .code {{font-family:"DejaVu Sans Mono",monospace;font-size:15px;fill:{INK}}}
    .small {{font-size:15px;fill:{MUTED}}}
    .link {{fill:none;stroke:#7D8AA5;stroke-width:1.8;marker-end:url(#arrow)}}
  </style>
  <rect width="1280" height="720" fill="white"/>
  <text class="title" x="40" y="54">How RF-DETR is physically pruned</text>
  <text class="sub" x="40" y="83">Two structural edits turn a trained Small or Medium checkpoint into a smaller dense model.</text>
  <rect x="40" y="108" width="1200" height="62" rx="10" fill="#EFEBFF"/>
  <text class="header" x="64" y="146">Best in-domain EMA checkpoint</text>
  <text class="body" x="1216" y="146" text-anchor="end">RF-DETR-Small / Medium</text>
  <path class="link" d="M640 171 V193 H332 V215"/>
  <path class="link" d="M640 193 H948 V215"/>
  <rect x="40" y="216" width="582" height="314" rx="12" fill="{PAPER}" stroke="{EDGE}"/>
  <rect x="658" y="216" width="582" height="314" rx="12" fill="{PAPER}" stroke="{EDGE}"/>
  <text class="header" x="64" y="255">DINOv2 MLP channels</text>
  <text class="body" x="64" y="285">Rank neurons in each of {blocks} blocks on 300 training images.</text>
  <text class="body" x="64" y="312">First-order Taylor score per neuron  ·  Σ |w · ∂L/∂w|</text>
  <text class="metric" x="64" y="350">{width:,} → {trimmed:,} hidden channels per block</text>
  <text class="label" x="74" y="381">FC1 rows + bias</text>
  {rows}
  <text class="label" x="354" y="381">FC2 columns</text>
  {cols}
  <text class="code" x="74" y="459">W1[keep, :], b1[keep]</text>
  <text class="code" x="354" y="459">W2[:, keep]</text>
  <text class="small" x="64" y="504">Slice matching rows and columns and rebuild the dense layers.</text>
  <text class="header" x="682" y="255">GroupDETR decoder queries</text>
  <text class="body" x="682" y="285">Use the first {retained} indices within each training group.</text>
  <text class="body" x="682" y="312">Apply the same slice to both learned embeddings.</text>
  <text class="metric" x="682" y="350">{queries} → {retained} queries per group</text>
  <text class="code" x="693" y="397">query_feat</text>
  {query}
  <text class="code" x="693" y="439">refpoint_embed</text>
  {anchor}
  <text class="small" x="682" y="504">Inference decodes one group with a Top-K limit of {top_k}.</text>
  <rect x="40" y="551" width="14" height="10" rx="2" fill="{PURPLE}"/>
  <text class="small" x="61" y="562">Retained</text>
  <rect x="151" y="551" width="14" height="10" rx="2" fill="#DDE3F0"/>
  <text class="small" x="172" y="562">Removed</text>
  <path class="link" d="M332 530 V570 H640 V597"/>
  <path d="M948 530 V570 H640" fill="none" stroke="#7D8AA5" stroke-width="1.8"/>
  <rect x="40" y="598" width="1200" height="66" rx="10" fill="#EFEBFF"/>
  <text class="header" x="64" y="639">Recovery fine-tuning</text>
  <path class="link" d="M395 631 H463"/>
  <text class="header" x="500" y="639">Static FP32 ONNX</text>
  <path class="link" d="M793 631 H861"/>
  <text class="header" x="898" y="639">TensorRT FP16</text>
  <text class="small" x="40" y="696">{heads} attention heads per backbone block  •  {small_depth} decoder layers (Small) / {medium_depth} (Medium)</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


GT = "#68D5F0"
TP = "#57EEA2"
FP = "#FFAA4D"
FN = "#FF8DCA"


@lru_cache(maxsize=None)
def font(size, bold=False):
    properties = fonts.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(fonts.findfont(properties), size)


def overlay(draw, xyxy, color, transform, dash=False):
    origin_x, origin_y, scale_x, scale_y = transform
    x1, y1, x2, y2 = [round(coord * scale + origin)
                      for coord, scale, origin in zip(xyxy, (scale_x, scale_y) * 2, (origin_x, origin_y) * 2)]
    if dash:
        for y in (y1, y2):
            for x in range(x1, x2 + 1, 12):
                draw.line((x, y, min(x + 7, x2), y), fill="#222E40", width=5)
                draw.line((x, y, min(x + 7, x2), y), fill=color, width=3)
        for x in (x1, x2):
            for y in range(y1, y2 + 1, 12):
                draw.line((x, y, x, min(y + 7, y2)), fill="#222E40", width=5)
                draw.line((x, y, x, min(y + 7, y2)), fill=color, width=3)
    else:
        draw.rectangle((x1, y1, x2, y2), outline="#222E40", width=5)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    return x1, y1, x2, y2


def score_tag(draw, coords, label, color, panel, occupied):
    tag_font = font(17, True)
    width = round(draw.textlength(label, font=tag_font)) + 14
    x = min(max(coords[0], panel[0]), panel[2] - width)
    candidates = (coords[1] - 25, coords[1] + 3, coords[3] + 3, coords[3] - 25, panel[3] - 24)
    y = next((y for y in candidates if panel[1] <= y <= panel[3] - 24 and all(
        x + width <= left or x >= right or y + 24 <= top or y >= bottom
        for left, top, right, bottom in occupied
    )), None)
    if y is None:
        raise ValueError("Confidence tags overlap in a selected case")
    occupied.append((x, y, x + width, y + 24))
    draw.rounded_rectangle((x, y, x + width, y + 24), radius=3, fill=INK)
    draw.text((x + 7, y + 12), label, font=tag_font, fill=color, anchor="lm")


def qualitative(group, cases, images, path):
    quantized = group == "int8"
    columns = INT8_COLS if quantized else COLS
    titles = {
        "dspcbsd": ("DsPCBSD+ defect detections", "PCB surface inspection  •  TensorRT FP16"),
        "neudet": ("NEU-DET defect detections", "Steel surface inspection  •  TensorRT FP16"),
        "int8": ("Box regression under INT8", "NEU-DET  •  Distribution Focal Loss (DFL) and DFL-free regression"),
    }
    width, outer, gap = 2064, 42, 16
    panel_width = (width - 2 * outer - gap * len(columns)) // (len(columns) + 1)
    panel_height = 260 if quantized else 235
    row_height = panel_height + 126
    first_row = 205
    height = first_row + row_height * len(cases["cases"]) + 14
    board = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(board)
    draw.text((outer, 30), titles[group][0], fill=INK, font=font(52, True))
    draw.text((outer, 99), titles[group][1], fill=MUTED, font=font(27))
    legend_x = outer
    for color, label in ((GT, "Ground truth"), (TP, "True positive"), (FP, "False positive"), (FN, "False negative")):
        draw.rounded_rectangle((legend_x, 151, legend_x + 22, 173), radius=4, fill=color, outline=INK, width=2)
        draw.text((legend_x + 34, 161), label, font=font(22), fill=MUTED, anchor="lm")
        legend_x += 53 + round(draw.textlength(label, font=font(22)))
    draw.text((width - outer, 161), "Frozen validation thresholds  •  IoU ≥ 0.50",
              font=font(22), fill=MUTED, anchor="rm")
    draw.line((outer, 190, width - outer, 190), fill=EDGE, width=2)

    for index, case in enumerate(cases["cases"]):
        row_y = first_row + row_height * index
        draw.text((outer, row_y + 5), case["title"], fill=INK, font=font(28, True))
        draw.text((width - outer, row_y + 23), Path(case["image"]).name, fill=MUTED, font=font(19), anchor="rm")
        with Image.open(images / case["image"]) as original:
            if list(original.size) != case["size"]:
                raise ValueError(f"Image dimensions differ from the benchmark fixture: {case['image']}")
            tile = ImageOps.contain(original.convert("RGB"), (panel_width, panel_height), Image.Resampling.BICUBIC)
        names = [("Ground Truth", ()), *columns]
        for col_index, (label, wrapped) in enumerate(names):
            x = outer + col_index * (panel_width + gap)
            center = x + panel_width // 2
            y = row_y + 82
            for line_index, line in enumerate(wrapped or (label,)):
                header_y = row_y + (52 if not wrapped else 47 + 23 * line_index)
                draw.text((center, header_y), line, fill=INK if line_index == 0 else MUTED,
                          font=font(20, line_index == 0), anchor="mm")
            draw.rectangle((x, y, x + panel_width - 1, y + panel_height - 1), fill="#E5EAF4")
            ox, oy = x + (panel_width - tile.width) // 2, y + (panel_height - tile.height) // 2
            board.paste(tile, (ox, oy))
            bounds = (x, y, x + panel_width - 1, y + panel_height - 1)
            transform = (ox, oy, (tile.width - 1) / case["size"][0], (tile.height - 1) / case["size"][1])
            boxes = case["ground_truth"]
            if col_index == 0:
                for _, *coords in boxes:
                    overlay(draw, coords, GT, transform)
                footer = f"{len(boxes)} annotated {'defect' if len(boxes) == 1 else 'defects'}"
            else:
                prediction = case["predictions"][label]
                for box_index in prediction["missed"]:
                    overlay(draw, boxes[box_index][1:], FN, transform, dash=True)
                tags = []
                for cls, x1, y1, x2, y2, score, gt_index in prediction["boxes"]:
                    status_color = TP if gt_index is not None else FP
                    coords = overlay(draw, (x1, y1, x2, y2), status_color, transform)
                    if quantized:
                        tags.append((coords, score, status_color))
                label_positions = []
                for coords, score, status_color in tags:
                    score_tag(draw, coords, f"{score:.2f}", status_color, bounds, label_positions)
                true = sum(box[-1] is not None for box in prediction["boxes"])
                false = len(prediction["boxes"]) - true
                footer = f"TP {true}   FP {false}   FN {len(prediction['missed'])}"
                if quantized and prediction["mean_matched_iou"] is not None:
                    footer += f"   IoU {prediction['mean_matched_iou']:.2f}"
            draw.rectangle(bounds, outline="#A0AEC6", width=1)
            draw.text((center, y + panel_height + 10), footer, fill=MUTED,
                      font=font(20, col_index > 0), anchor="mt")
    indexed = board.quantize(colors=112, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = indexed.getpalette()[: 112 * 3]
    for color in (GT, TP, FP, FN, INK, MUTED, EDGE, "#FFFFFF", "#E5EAF4"):
        palette.extend(ImageColor.getrgb(color))
    indexed.putpalette(palette)
    indexed = board.quantize(palette=indexed, dither=Image.Dither.NONE)
    indexed.save(path, dpi=(300, 300), optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--output", type=Path, default=ROOT / "assets")
    parser.add_argument("--dspcbsd-images", type=Path, default=ROOT / "outputs" / "dspcbsd" / "data")
    parser.add_argument("--neudet-images", type=Path, default=ROOT / "datasets" / "neu_det")
    parser.add_argument("--vectors-only", action="store_true", help="Regenerate the SVG figures without dataset images.")
    args = parser.parse_args()
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "prune-trt"})
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {key: read_csv(args.benchmarks / f"{key}_benchmark.csv") for key, _ in DATASETS}
    pareto(tables, args.output / "pareto_accuracy_latency.svg")
    convergence(read_csv(args.benchmarks / "training_curves.csv"), args.output / "convergence_4models.svg")
    compression(tables, args.output / "pruning_compression_bars.svg")
    workflow(tables, args.output / "pruning_workflow.svg")
    if not args.vectors_only:
        fixtures = read_json(args.benchmarks / "qualitative_cases.json")
        qualitative("dspcbsd", fixtures["dspcbsd"], args.dspcbsd_images, args.output / "qualitative_dspcbsd.png")
        qualitative("neudet", fixtures["neudet"], args.neudet_images, args.output / "qualitative_neudet.png")
        qualitative("int8", fixtures["int8"], args.neudet_images, args.output / "qualitative_int8_dfl.png")


if __name__ == "__main__":
    main()
