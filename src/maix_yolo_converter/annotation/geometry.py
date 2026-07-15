from __future__ import annotations

from collections.abc import Iterable

from .models import Detection


def clip_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    left, right = sorted((max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))))
    top, bottom = sorted((max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))))
    return left, top, right, bottom


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def non_max_suppression(detections: Iterable[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    grouped: dict[str, list[Detection]] = {}
    for item in detections:
        grouped.setdefault(item.class_id, []).append(item)
    kept: list[Detection] = []
    for candidates in grouped.values():
        candidates = sorted(candidates, key=lambda item: item.confidence, reverse=True)
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            candidates = [item for item in candidates if box_iou(best.box, item.box) <= iou_threshold]
    return kept


def yolo_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("图片宽高必须大于 0")
    x1, y1, x2, y2 = clip_box(box, width, height)
    return (
        ((x1 + x2) / 2.0) / width,
        ((y1 + y2) / 2.0) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )

