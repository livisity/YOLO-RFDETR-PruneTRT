from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit


def compare_queries(reference: tuple, candidate: tuple) -> dict:
    boxes, logits = (value[0] for value in reference)
    other_boxes, other_logits = (value[0] for value in candidate)
    if (boxes.shape != other_boxes.shape or logits.shape != other_logits.shape
        or not all(np.isfinite(array).all() for array in (boxes, logits, other_boxes, other_logits))):
        raise RuntimeError("RF-DETR outputs are nonfinite or have an unequal shape")

    scores, other_scores = expit(logits), expit(other_logits)
    box_distances = np.abs(boxes[:, None] - other_boxes[None, :]).max(axis=2)
    score_distances = np.abs(scores[:, None] - other_scores[None, :]).max(axis=2)
    row, col = linear_sum_assignment(box_distances + score_distances)
    box_error, score_error = box_distances[row, col], score_distances[row, col]
    best_scores, other_best_scores = scores[row].max(axis=1), other_scores[col].max(axis=1)
    meaningful = np.maximum(best_scores, other_best_scores) >= 0.10
    meaningful[np.argmax(best_scores)] = True
    stats = {
        "reordered_queries": int(np.count_nonzero(row != col)),
        "box_max_abs_in_index_order": float(np.max(np.abs(boxes - other_boxes))),
        "matched_box_p95_abs": float(np.percentile(box_error, 95)),
        "matched_logit_max_abs": float(np.max(np.abs(logits[row] - other_logits[col]))),
        "matched_score_p95_abs": float(np.percentile(score_error, 95)),
        "score_ge_0_10_or_top_query_count": int(meaningful.sum()),
        "meaningful_box_p95_abs": float(np.percentile(box_error[meaningful], 95)),
        "meaningful_score_p95_abs": float(np.percentile(score_error[meaningful], 95)),
        "meaningful_box_max_abs": float(box_error[meaningful].max()),
        "meaningful_score_max_abs": float(score_error[meaningful].max()),
    }
    return stats


def require_smoke_parity(stats: dict) -> None:
    if (stats["matched_box_p95_abs"] > 0.025 or stats["matched_score_p95_abs"] > 0.005
        or stats["meaningful_box_max_abs"] > 0.01 or stats["meaningful_score_max_abs"] > 0.02):
        raise RuntimeError(f"RF-DETR semantic query parity exceeded its geometry or score tolerance: {stats}")


def require_deployment_parity(stats: dict) -> None:
    # Low-confidence proposals can enter or leave the encoder TopK near its cutoff.
    # Keep their errors in the report and enforce box parity on scoring queries.
    if (stats["matched_score_p95_abs"] > 0.005 or stats["meaningful_box_max_abs"] > 0.01
        or stats["meaningful_score_max_abs"] > 0.02):
        raise RuntimeError(f"RF-DETR deployment parity exceeded its geometry or score tolerance: {stats}")
