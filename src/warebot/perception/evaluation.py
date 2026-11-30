"""Object-level detection scoring against independent simulator annotations."""

import math


def intersection_over_union(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    return overlap / max(1, aw * ah + bw * bh - overlap)


def score_frame(candidates, truth, minimum_iou=0.3):
    """One-to-one matching by colour and IoU; duplicate predictions remain false positives."""
    options = sorted(
        (
            (intersection_over_union(item.bbox, target["bbox"]), i, j)
            for i, item in enumerate(candidates)
            for j, target in enumerate(truth)
            if item.detection.color == target["color"]
        ),
        reverse=True,
    )
    used_predictions, used_truth, matches = set(), set(), []
    for overlap, i, j in options:
        if overlap < minimum_iou or i in used_predictions or j in used_truth:
            continue
        used_predictions.add(i)
        used_truth.add(j)
        detection = candidates[i].detection
        x, y = truth[j]["robot_xy"]
        error = math.hypot(
            detection.distance * math.cos(detection.bearing) - x,
            detection.distance * math.sin(detection.bearing) - y,
        )
        matches.append(
            {
                "prediction": i,
                "truth_id": truth[j]["id"],
                "iou": overlap,
                "position_error_to_centre_m": error,
            }
        )
    return {
        "true_positives": len(matches),
        "false_positives": len(candidates) - len(matches),
        "false_negatives": len(truth) - len(matches),
        "matches": matches,
    }


def summarise_frames(frames):
    tp = sum(row["true_positives"] for row in frames)
    fp = sum(row["false_positives"] for row in frames)
    fn = sum(row["false_negatives"] for row in frames)
    errors = [m["position_error_to_centre_m"] for row in frames for m in row["matches"]]
    return {
        "frames": len(frames),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "position_rmse_to_centre_m": math.sqrt(sum(e * e for e in errors) / len(errors))
        if errors
        else None,
        "max_position_error_to_centre_m": max(errors, default=None),
    }
