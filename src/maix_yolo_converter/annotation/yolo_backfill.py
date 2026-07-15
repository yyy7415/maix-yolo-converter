from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from .geometry import box_iou
from .models import AnnotationProject, Detection, ImageRecord, ObjectTrack


class YoloDetectionBackend(Protocol):
    model_id: str
    def detect(self, image_path: Path, classes: Sequence[object]) -> list[Detection]: ...


class UltralyticsYoloBackend:
    def __init__(self, model_path: Path, confidence: float = 0.25, device: str = "0") -> None:
        self.model_path = Path(model_path)
        self.model_id = str(self.model_path)
        self.confidence = confidence
        self.device = device
        self._model = None

    def prepare(self) -> None:
        if self._model is not None: return
        from ultralytics import YOLO
        self._model = YOLO(str(self.model_path))

    def detect(self, image_path: Path, classes: Sequence[object]) -> list[Detection]:
        self.prepare(); assert self._model is not None
        result = self._model.predict(str(image_path), conf=self.confidence, device=self.device, verbose=False)[0]
        class_ids = [getattr(item, "class_id") for item in classes]
        detections: list[Detection] = []
        if result.boxes is None: return detections
        boxes = result.boxes.xyxy.detach().cpu().tolist()
        scores = result.boxes.conf.detach().cpu().tolist()
        indices = result.boxes.cls.detach().cpu().int().tolist()
        for box, score, index in zip(boxes, scores, indices):
            if 0 <= index < len(class_ids):
                detections.append(Detection(class_ids[index], *map(float, box), float(score), source="yolo_backfill_candidate"))
        return detections


def _interpolated_box(track: ObjectTrack, fingerprint: str) -> tuple[float, float, float, float] | None:
    target = next((item for item in track.frames if item.image_fingerprint == fingerprint), None)
    if target is None: return None
    valid = sorted((item for item in track.frames if item.box is not None and item.review_status == "accepted"), key=lambda item: item.frame_index)
    before = [item for item in valid if item.frame_index < target.frame_index]
    after = [item for item in valid if item.frame_index > target.frame_index]
    if before and after:
        left, right = before[-1], after[0]
        ratio = (target.frame_index - left.frame_index) / (right.frame_index - left.frame_index)
        return tuple(float(a + (b - a) * ratio) for a, b in zip(left.box, right.box))  # type: ignore[arg-type]
    neighbor = before[-1] if before else (after[0] if after else None)
    return neighbor.box if neighbor else None


class YoloBackfillService:
    def __init__(self, backend: YoloDetectionBackend, agreement_iou: float = 0.30) -> None:
        self.backend = backend; self.agreement_iou = agreement_iou; self._cancel = threading.Event()

    def cancel(self) -> None: self._cancel.set()

    def backfill(
        self, project: AnnotationProject, project_path: Path,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, int]:
        self._cancel.clear(); progress = progress or (lambda _c, _t, _m: None)
        targets = [item for item in project.images if item.review_status != "approved" and not item.true_negative]
        accepted, review = 0, 0
        for index, record in enumerate(targets, start=1):
            if self._cancel.is_set():
                project.save(project_path); raise RuntimeError("专用 YOLO 回标已取消，进度已保存")
            progress(index - 1, len(targets), f"专用 YOLO 回标：{Path(record.source_path).name}")
            detections = self.backend.detect(Path(record.source_path), project.classes)
            agreed: list[Detection] = []
            for detection in detections:
                tracks = [item for item in project.tracks if item.class_id == detection.class_id and item.review_status == "accepted"]
                expected = next((box for box in (_interpolated_box(track, record.fingerprint) for track in tracks) if box), None)
                if expected and box_iou(expected, detection.box) >= self.agreement_iou:
                    detection.source = "yolo_sam2_agreement"; agreed.append(detection)
            if agreed:
                record.detections.extend(agreed); record.review_status = "approved"; record.processed = True; accepted += 1
            elif detections:
                record.candidate_detections = detections; review += 1
            project.save(project_path); progress(index, len(targets), f"已回标 {index}/{len(targets)}")
        return {"accepted": accepted, "needs_review": review, "processed": len(targets)}
