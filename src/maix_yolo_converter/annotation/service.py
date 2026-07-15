from __future__ import annotations

import hashlib
import copy
import threading
from dataclasses import dataclass
from collections.abc import Callable, Sequence
from pathlib import Path
from uuid import uuid4

from .geometry import box_iou
from .interfaces import DetectionBackend, ReferenceFilterBackend, VisionApiBackend
from .models import AnnotationProject, AnnotationRun, ImageRecord, fingerprint_file
from .sequences import group_image_sequences
from .tiled_detection import validate_english_prompts


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(f"图片目录不存在：{directory}")
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGES),
        key=lambda path: str(path).casefold(),
    )


def representative_images(records: Sequence[ImageRecord], limit: int = 12) -> list[Path]:
    ordered = sorted(records, key=lambda item: hashlib.sha256(item.fingerprint.encode()).hexdigest())
    if len(ordered) <= limit:
        return [Path(item.source_path) for item in ordered]
    indices = [round(index * (len(ordered) - 1) / (limit - 1)) for index in range(limit)]
    return [Path(ordered[index].source_path) for index in indices]


def select_risk_records(
    records: Sequence[ImageRecord], low_confidence: float = 0.45, sample_ratio: float = 0.1, limit: int = 100
) -> list[ImageRecord]:
    selected: dict[str, ImageRecord] = {}
    for record in records:
        conflict = any(
            a.class_id != b.class_id and box_iou(a.box, b.box) > 0.7
            for index, a in enumerate(record.detections) for b in record.detections[index + 1:]
        )
        if not record.detections or any(item.confidence < low_confidence for item in record.detections) or conflict:
            selected[record.fingerprint] = record
    sample_count = min(limit, round(len(records) * sample_ratio))
    sampled = sorted(records, key=lambda item: hashlib.sha256(("sample|" + item.fingerprint).encode()).hexdigest())[:sample_count]
    for record in sampled:
        selected.setdefault(record.fingerprint, record)
    return list(selected.values())[:limit]


@dataclass(frozen=True)
class AppendImagesResult:
    source_dir: str
    added: int
    duplicates: int
    unreadable: int
    added_fingerprints: tuple[str, ...]
    errors: tuple[str, ...] = ()


class AnnotationService:
    def __init__(
        self, detection_backend: DetectionBackend,
        reference_filter: ReferenceFilterBackend | None = None,
    ) -> None:
        self.detection_backend = detection_backend
        self.reference_filter = reference_filter
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def reset_cancel(self) -> None:
        self._cancel.clear()

    def scan(self, project: AnnotationProject) -> list[ImageRecord]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("缺少 Pillow，无法读取图片") from exc
        existing = {item.fingerprint: item for item in project.images}
        if not project.source_dirs and project.source_dir:
            project.source_dirs = [project.source_dir]
        old_sequences = list(project.sequences)
        records: list[ImageRecord] = []
        seen: set[str] = set()
        unavailable_roots: list[Path] = []
        for raw_source in project.source_dirs:
            source = Path(raw_source).resolve()
            if not source.is_dir():
                unavailable_roots.append(source)
                continue
            for path in discover_images(source):
                fingerprint = fingerprint_file(path)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                if fingerprint in existing:
                    record = existing[fingerprint]
                    record.source_path = str(path)
                else:
                    with Image.open(path) as image:
                        width, height = image.size
                    record = ImageRecord(str(path), width, height, fingerprint)
                records.append(record)

        # A disconnected drive or temporarily renamed source directory must not
        # erase already reviewed labels and tracks from the project.
        for record in project.images:
            if record.fingerprint in seen:
                continue
            source_path = Path(record.source_path).resolve()
            if any(source_path == root or root in source_path.parents for root in unavailable_roots):
                records.append(record)
                seen.add(record.fingerprint)
        project.images = records
        project.sequences = group_image_sequences(
            records, float(project.settings.get("sequence_gap_seconds", 2.0))
        )
        self._reconcile_tracks_after_regroup(project, old_sequences)
        return records

    @staticmethod
    def _reconcile_tracks_after_regroup(project: AnnotationProject, old_sequences: list) -> None:
        if not project.tracks:
            return
        old_fingerprints = {item.sequence_id: item.image_fingerprints for item in old_sequences}
        new_sequence_by_fingerprint = {
            fingerprint: sequence for sequence in project.sequences for fingerprint in sequence.image_fingerprints
        }
        new_index = {
            sequence.sequence_id: {fingerprint: index for index, fingerprint in enumerate(sequence.image_fingerprints)}
            for sequence in project.sequences
        }
        migrated = []
        for track in project.tracks:
            old_sequence = old_fingerprints.get(track.sequence_id, [])
            seed_pairs = []
            for seed in track.seeds:
                fingerprint = seed.image_fingerprint or (
                    old_sequence[seed.frame_index] if 0 <= seed.frame_index < len(old_sequence) else ""
                )
                if fingerprint in new_sequence_by_fingerprint:
                    seed_pairs.append((fingerprint, seed))
            frame_pairs = []
            for frame in track.frames:
                fingerprint = frame.image_fingerprint or (
                    old_sequence[frame.frame_index] if 0 <= frame.frame_index < len(old_sequence) else ""
                )
                if fingerprint in new_sequence_by_fingerprint:
                    frame_pairs.append((fingerprint, frame))
            sequence_ids = []
            for fingerprint, _item in seed_pairs + frame_pairs:
                sequence_id = new_sequence_by_fingerprint[fingerprint].sequence_id
                if sequence_id not in sequence_ids:
                    sequence_ids.append(sequence_id)
            if not sequence_ids:
                track.error = "轨迹图片已不在当前扫描结果中"
                migrated.append(track)
                continue
            for part_index, sequence_id in enumerate(sequence_ids):
                clone = copy.deepcopy(track)
                if part_index:
                    clone.track_id = uuid4().hex
                    clone.run_id = uuid4().hex
                clone.sequence_id = sequence_id
                clone.seeds = []
                for fingerprint, seed in seed_pairs:
                    if new_sequence_by_fingerprint[fingerprint].sequence_id != sequence_id: continue
                    value = copy.deepcopy(seed); value.image_fingerprint = fingerprint
                    value.frame_index = new_index[sequence_id][fingerprint]; clone.seeds.append(value)
                clone.frames = []
                for fingerprint, frame in frame_pairs:
                    if new_sequence_by_fingerprint[fingerprint].sequence_id != sequence_id: continue
                    value = copy.deepcopy(frame); value.image_fingerprint = fingerprint
                    value.frame_index = new_index[sequence_id][fingerprint]; clone.frames.append(value)
                if "all input arrays must have the same shape" in clone.error:
                    clone.error = ""
                if clone.review_status not in {"accepted", "rejected"}:
                    clone.review_status = "needs_review" if clone.flagged_frames else "unreviewed"
                if clone.track_id != track.track_id:
                    allowed = set(new_index[sequence_id])
                    for record in project.images:
                        if record.fingerprint not in allowed: continue
                        for detection in record.detections:
                            if detection.track_id == track.track_id: detection.track_id = clone.track_id
                migrated.append(clone)
        project.tracks = migrated

    def append_directory(self, project: AnnotationProject, source_dir: Path) -> AppendImagesResult:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("缺少 Pillow，无法读取图片") from exc
        directory = Path(source_dir).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"新增图片目录不存在：{directory}")
        existing = project.image_by_fingerprint
        added: list[ImageRecord] = []
        duplicates = 0
        errors: list[str] = []
        for path in discover_images(directory):
            if self._cancel.is_set():
                raise RuntimeError("追加图片已取消")
            try:
                fingerprint = fingerprint_file(path)
                if fingerprint in existing:
                    duplicates += 1
                    continue
                with Image.open(path) as image:
                    width, height = image.size
                record = ImageRecord(str(path), width, height, fingerprint)
                existing[fingerprint] = record
                added.append(record)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        old_sequences = list(project.sequences)
        project.images.extend(added)
        normalized = str(directory)
        known = {str(Path(value).resolve()).casefold() for value in project.source_dirs if value}
        if normalized.casefold() not in known:
            project.source_dirs.append(normalized)
        project.sequences = group_image_sequences(
            project.images, float(project.settings.get("sequence_gap_seconds", 2.0))
        )
        self._reconcile_tracks_after_regroup(project, old_sequences)
        return AppendImagesResult(
            normalized, len(added), duplicates, len(errors),
            tuple(item.fingerprint for item in added), tuple(errors),
        )

    def annotate(
        self,
        project: AnnotationProject,
        project_path: Path,
        progress: Callable[[int, int, str], None] | None = None,
        force: bool = False,
        records: Sequence[ImageRecord] | None = None,
    ) -> AnnotationProject:
        project.validate_for_annotation()
        validate_english_prompts(project.classes)
        self.reset_cancel()
        if not project.images:
            self.scan(project)
        progress = progress or (lambda current, total, message: None)
        selected_records = list(records) if records is not None else project.images
        total = len(selected_records)
        prepare_detector = getattr(self.detection_backend, "prepare", None)
        if callable(prepare_detector):
            progress(0, total, "正在准备 Grounding DINO 模型...")
            prepare_detector()
        if self.reference_filter is not None and any(item.reference_images for item in project.classes):
            prepare_filter = getattr(self.reference_filter, "prepare", None)
            if callable(prepare_filter):
                progress(0, total, "正在准备示例图筛选模型...")
                prepare_filter()
        for index, record in enumerate(selected_records, start=1):
            if self._cancel.is_set():
                project.save(project_path)
                raise RuntimeError("自动标注任务已取消，进度已保存")
            if record.processed and not force:
                progress(index, total, f"跳过已处理：{Path(record.source_path).name}")
                continue
            progress(index - 1, total, f"正在标注：{Path(record.source_path).name}")
            try:
                detections = self.detection_backend.detect(Path(record.source_path), project.classes)
                if self.reference_filter is not None:
                    detections = self.reference_filter.filter(Path(record.source_path), detections, project.classes)
                # v2 detections only recommend track seeds; they are not training labels.
                record.candidate_detections = detections
                record.error = ""
                record.processed = True
            except Exception as exc:
                record.error = str(exc)
                record.processed = False
            project.save(project_path)
            progress(index, total, f"已完成 {index}/{total}")
        project.runs.append(
            AnnotationRun(
                kind="grounding_candidates",
                model_id=str(getattr(self.detection_backend, "model_id", "")),
                metadata={"images": total},
            )
        )
        project.save(project_path)
        return project

    def review_with_api(
        self,
        project: AnnotationProject,
        backend: VisionApiBackend,
        records: Sequence[ImageRecord],
        project_path: Path,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.reset_cancel()
        progress = progress or (lambda current, total, message: None)
        total = len(records)
        for index, record in enumerate(records, start=1):
            if self._cancel.is_set():
                project.save(project_path)
                raise RuntimeError("API 复核任务已取消，进度已保存")
            progress(index - 1, total, f"正在复核：{Path(record.source_path).name}")
            try:
                record.findings = backend.review_image(Path(record.source_path), record, project.classes)
            except Exception as exc:
                record.findings = []
                record.error = f"API 复核失败：{exc}"
            project.save(project_path)
            progress(index, total, f"已复核 {index}/{total}")
