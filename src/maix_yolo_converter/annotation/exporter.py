from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

from ..storage import ProjectStorageLayout, StoragePolicy

from .augmentation import (
    SPECIALIZED_AUGMENTATION_COUNT,
    save_augmented_image,
    specialized_detection_augmentations,
)
from .geometry import yolo_box
from .models import AnnotationProject, ImageRecord


def _sort_key(record: ImageRecord, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{record.fingerprint}|{record.source_path}".encode("utf-8")).hexdigest()


def deterministic_split(
    records: list[ImageRecord], val_ratio: float = 0.2, seed: int = 42
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    if len(records) < 2:
        raise ValueError("至少需要两张可导出图片，才能生成训练集和验证集")
    groups: dict[tuple[str, ...], list[ImageRecord]] = defaultdict(list)
    for record in records:
        signature = tuple(sorted({item.class_id for item in record.detections}))
        groups[signature].append(record)
    train: list[ImageRecord] = []
    val: list[ImageRecord] = []
    for group in groups.values():
        ordered = sorted(group, key=lambda item: _sort_key(item, seed))
        count = round(len(ordered) * val_ratio) if len(ordered) > 1 else 0
        count = min(max(count, 0), len(ordered) - 1)
        val.extend(ordered[:count])
        train.extend(ordered[count:])
    target = max(1, min(len(records) - 1, round(len(records) * val_ratio)))
    if len(val) < target:
        movable = sorted(train, key=lambda item: _sort_key(item, seed + 1))
        while len(val) < target and len(train) > 1:
            item = movable.pop(0)
            train.remove(item)
            val.append(item)
    elif len(val) > target:
        ordered = sorted(val, key=lambda item: _sort_key(item, seed + 2))
        while len(val) > target:
            item = ordered.pop(0)
            val.remove(item)
            train.append(item)
    return sorted(train, key=lambda item: item.source_path), sorted(val, key=lambda item: item.source_path)


def _versioned_directory(root: Path, prefix: str = "dataset") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{prefix}_{stamp}"
    index = 2
    while candidate.exists():
        candidate = root / f"{prefix}_{stamp}_{index}"
        index += 1
    return candidate


def _stable_filename(record: ImageRecord) -> str:
    path = Path(record.source_path)
    suffix = path.suffix.lower() or ".jpg"
    digest = hashlib.sha1(f"{record.source_path}|{record.fingerprint}".encode("utf-8")).hexdigest()[:10]
    stem = "".join(char if char.isalnum() or char in "-_" else "_" for char in path.stem)[:80] or "image"
    return f"{stem}_{digest}{suffix}"


@dataclass(frozen=True)
class ExportOptions:
    val_ratio: float = 0.2
    seed: int = 42
    include_augmentations: bool | None = None
    low_confidence_threshold: float = 0.45
    include_fingerprints: tuple[str, ...] | None = None


@dataclass
class ExportPlan:
    train: list[ImageRecord] = field(repr=False)
    val: list[ImageRecord] = field(repr=False)
    sequence_mode: bool = False
    include_augmentations: bool = False
    safe_excluded_target_not_visible: int = 0
    excluded_rejected: int = 0
    excluded_uncertain: int = 0
    unreviewed_images: int = 0
    low_confidence_images: int = 0
    api_risk_images: int = 0
    estimated_original_images: int = 0
    estimated_augmented_images: int = 0
    excluded_out_of_scope: int = 0

    @property
    def records(self) -> list[ImageRecord]:
        return [*self.train, *self.val]

    @property
    def estimated_output_images(self) -> int:
        return self.estimated_original_images + self.estimated_augmented_images

    @property
    def estimated_output_labels(self) -> int:
        return self.estimated_output_images

    @property
    def has_quality_risks(self) -> bool:
        return bool(self.unreviewed_images or self.low_confidence_images or self.api_risk_images or self.excluded_uncertain)


@dataclass(frozen=True)
class ExportProgress:
    stage: str
    processed_images: int
    total_images: int
    current_file: str = ""
    outputs_written: int = 0
    estimated_outputs: int = 0


@dataclass(frozen=True)
class ExportResult:
    data_yaml: Path
    output_dir: Path
    report_path: Path
    plan: ExportPlan


class ExportCancelled(RuntimeError):
    pass


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise ExportCancelled("数据集导出已取消")


def build_export_plan(project: AnnotationProject, options: ExportOptions | None = None) -> ExportPlan:
    options = options or ExportOptions()
    project.validate_for_annotation()
    sequence_mode = bool(project.tracks or project.settings.get("sequence_tracking_enabled", False))
    include_augmentations = (
        bool(project.settings.get("specialized_augmentation", False))
        if options.include_augmentations is None else options.include_augmentations
    )
    uncertain_fingerprints: set[str] = set()
    rejected_empty_fingerprints: set[str] = set()
    if sequence_mode:
        for track in project.tracks:
            if track.review_status in {"unreviewed", "needs_review"}:
                uncertain_fingerprints.update(frame.image_fingerprint for frame in track.frames)
            rejected_empty_fingerprints.update(
                frame.image_fingerprint for frame in track.frames
                if frame.review_status == "rejected" and frame.box is None
            )
        records = [
            item for item in project.images
            if item.fingerprint not in uncertain_fingerprints
            and item.review_status != "rejected"
            and ((item.review_status == "approved" and bool(item.detections)) or item.true_negative)
        ]
    else:
        records = [item for item in project.images if item.review_status != "rejected"]

    selected_before_scope = list(records)
    scope = set(options.include_fingerprints) if options.include_fingerprints is not None else None
    if scope is not None:
        records = [item for item in records if item.fingerprint in scope]
    out_of_scope_ids = {id(item) for item in selected_before_scope if scope is not None and item.fingerprint not in scope}

    record_ids = {id(item) for item in records}
    safe_invisible = [
        item for item in project.images
        if item.excluded_reason == "target_not_visible" or item.fingerprint in rejected_empty_fingerprints
    ]
    safe_ids = {id(item) for item in safe_invisible}
    rejected = [item for item in project.images if item.review_status == "rejected" and id(item) not in safe_ids]
    rejected_ids = {id(item) for item in rejected}
    unresolved = [
        item for item in project.images
        if id(item) not in record_ids and id(item) not in safe_ids and id(item) not in rejected_ids
        and id(item) not in out_of_scope_ids
    ]
    train, val = deterministic_split(records, options.val_ratio, options.seed)
    augmented = (
        sum(bool(item.detections) for item in train) * SPECIALIZED_AUGMENTATION_COUNT
        if include_augmentations else 0
    )
    return ExportPlan(
        train=train,
        val=val,
        sequence_mode=sequence_mode,
        include_augmentations=include_augmentations,
        safe_excluded_target_not_visible=len(safe_invisible),
        excluded_rejected=len(rejected),
        excluded_uncertain=len(unresolved),
        unreviewed_images=sum(item.review_status == "unreviewed" for item in records),
        low_confidence_images=sum(
            any(box.confidence < options.low_confidence_threshold for box in item.detections)
            for item in records
        ),
        api_risk_images=sum(item.has_api_risk for item in records),
        estimated_original_images=len(records),
        estimated_augmented_images=augmented,
        excluded_out_of_scope=len(out_of_scope_ids),
    )


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def find_incomplete_exports(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (path for path in root.iterdir() if path.is_dir() and (path / ".incomplete").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def find_legacy_incomplete_exports(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (
            path for path in root.iterdir()
            if path.is_dir() and path.name.startswith("dataset_")
            and not (path / ".incomplete").exists() and not (path / "data.yaml").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def cleanup_incomplete_export(path: Path, root: Path) -> None:
    resolved = path.resolve(); expected_root = root.resolve()
    if resolved.parent != expected_root or not (resolved / ".incomplete").is_file():
        raise ValueError("拒绝清理：目录不属于当前输出根目录或缺少未完成标记")
    shutil.rmtree(resolved)


def cleanup_legacy_incomplete_export(path: Path, root: Path) -> None:
    resolved = path.resolve(); expected_root = root.resolve()
    if resolved.parent != expected_root or not resolved.name.startswith("dataset_") or (resolved / "data.yaml").exists():
        raise ValueError("拒绝清理：不是当前输出根目录内的旧版未完成数据集")
    shutil.rmtree(resolved)


class YoloDatasetExporter:
    def __init__(self, val_ratio: float = 0.2, seed: int = 42, include_augmentations: bool | None = None) -> None:
        self.options = ExportOptions(val_ratio, seed, include_augmentations)

    def plan(self, project: AnnotationProject) -> ExportPlan:
        return build_export_plan(project, self.options)

    def export(
        self,
        project: AnnotationProject,
        progress: Callable[[ExportProgress], None] | None = None,
        token: CancellationToken | None = None,
    ) -> Path:
        return self.export_result(project, progress, token).data_yaml

    def export_result(
        self,
        project: AnnotationProject,
        progress: Callable[[ExportProgress], None] | None = None,
        token: CancellationToken | None = None,
    ) -> ExportResult:
        token = token or CancellationToken()
        plan = self.plan(project)
        layout = ProjectStorageLayout.current()
        output_root = StoragePolicy((layout.root, layout.project_root)).assert_write_path(
            project.output_root, "数据集输出目录"
        )
        output_root.mkdir(parents=True, exist_ok=True)
        output = _versioned_directory(output_root)
        output.mkdir(parents=False)
        marker = output / ".incomplete"
        marker.write_text("dataset export in progress\n", encoding="utf-8")
        try:
            return self._write(project, plan, output, marker, progress, token)
        except BaseException:
            # Only remove a freshly allocated directory that still carries our marker.
            if marker.is_file() and output.parent == output_root:
                try:
                    shutil.rmtree(output)
                except OSError:
                    pass
            raise

    def _write(
        self,
        project: AnnotationProject,
        plan: ExportPlan,
        output: Path,
        marker: Path,
        progress: Callable[[ExportProgress], None] | None,
        token: CancellationToken,
    ) -> ExportResult:
        for split in ("train", "val"):
            (output / "images" / split).mkdir(parents=True)
            (output / "labels" / split).mkdir(parents=True)
        class_index = {item.class_id: index for index, item in enumerate(project.classes)}
        class_counts: Counter[str] = Counter()
        augmented_images = 0
        processed = 0
        outputs_written = 0
        total = plan.estimated_original_images

        def emit(stage: str, current_file: str = "") -> None:
            if progress:
                progress(ExportProgress(stage, processed, total, current_file, outputs_written, plan.estimated_output_images))

        def label_lines(detections, record):
            lines: list[str] = []
            for detection in detections:
                if detection.class_id not in class_index:
                    continue
                cx, cy, width, height = yolo_box(detection.box, record.width, record.height)
                if width <= 0.0 or height <= 0.0:
                    continue
                lines.append(f"{class_index[detection.class_id]} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
                class_counts[detection.class_id] += 1
            return lines

        emit("准备导出")
        for split, items in (("train", plan.train), ("val", plan.val)):
            for record in items:
                token.raise_if_cancelled()
                source = Path(record.source_path)
                if not source.exists():
                    raise FileNotFoundError(f"源图片不存在：{source}")
                emit("复制原图", source.name)
                name = _stable_filename(record)
                shutil.copy2(source, output / "images" / split / name)
                token.raise_if_cancelled()
                lines = label_lines(record.detections, record)
                _atomic_text(
                    output / "labels" / split / f"{Path(name).stem}.txt",
                    "\n".join(lines) + ("\n" if lines else ""),
                )
                outputs_written += 1
                if split == "train" and plan.include_augmentations and record.detections:
                    for sample in specialized_detection_augmentations(source, record.detections, record.width, record.height):
                        token.raise_if_cancelled()
                        emit("生成增强图", source.name)
                        aug_name = f"{Path(name).stem}__{sample.suffix}{Path(name).suffix}"
                        save_augmented_image(sample.image, output / "images" / split / aug_name)
                        token.raise_if_cancelled()
                        aug_lines = label_lines(sample.detections, record)
                        _atomic_text(
                            output / "labels" / split / f"{Path(aug_name).stem}.txt",
                            "\n".join(aug_lines) + ("\n" if aug_lines else ""),
                        )
                        augmented_images += 1
                        outputs_written += 1
                processed += 1
                emit("已完成", source.name)

        token.raise_if_cancelled()
        emit("写入数据集配置")
        data = {
            "path": str(output.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": len(project.classes),
            "names": [item.name for item in project.classes],
        }
        _atomic_text(output / "data.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        project.save(output / "annotation_project.json")
        report = {
            "format_version": 3,
            "train_images": len(plan.train),
            "val_images": len(plan.val),
            "exported_originals": plan.estimated_original_images,
            "exported_augmentations": augmented_images,
            "unreviewed_images": plan.unreviewed_images,
            "approved_images": sum(item.review_status == "approved" for item in plan.records),
            "rejected_images": plan.excluded_rejected,
            "safe_excluded_target_not_visible": plan.safe_excluded_target_not_visible,
            "excluded_uncertain": plan.excluded_uncertain,
            "excluded_out_of_scope": plan.excluded_out_of_scope,
            "empty_images": sum(not item.detections for item in plan.records),
            "true_negative_images": sum(item.true_negative for item in plan.records),
            "augmented_train_images": augmented_images,
            "augmentation_profile": (
                ["MotionBlur", "GaussianBlur", "brightness", "scale", "boundary_translation", "background_fill"]
                if augmented_images else []
            ),
            "api_risk_images": plan.api_risk_images,
            "low_confidence_images": plan.low_confidence_images,
            "class_counts": {item.name: class_counts[item.class_id] for item in project.classes},
            "split": {"val_ratio": self.options.val_ratio, "seed": self.options.seed},
        }
        reports = output / "reports"
        reports.mkdir()
        report_path = reports / "summary.json"
        _atomic_text(report_path, json.dumps(report, ensure_ascii=False, indent=2))
        token.raise_if_cancelled()
        marker.unlink()
        emit("导出完成")
        return ExportResult(output / "data.yaml", output, report_path, plan)


class DatasetExportService:
    def __init__(self, options: ExportOptions | None = None, history_registry=None) -> None:
        self.options = options or ExportOptions(include_augmentations=False)
        self.token = CancellationToken()
        self.history_registry = history_registry

    def cancel(self) -> None:
        self.token.cancel()

    def plan(self, project: AnnotationProject) -> ExportPlan:
        return build_export_plan(project, self.options)

    def export(
        self, project: AnnotationProject, progress: Callable[[ExportProgress], None] | None = None
    ) -> ExportResult:
        exporter = YoloDatasetExporter(
            self.options.val_ratio, self.options.seed, self.options.include_augmentations
        )
        result = exporter.export_result(project, progress, self.token)
        if self.history_registry is not None:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            try:
                self.history_registry.create_success(
                    "dataset", f"{project.name} · 数据集 · {stamp}", result.output_dir,
                    data_yaml=str(result.data_yaml), primary_artifact=str(result.data_yaml),
                    parameters={
                        "exported_originals": result.plan.estimated_original_images,
                        "exported_augmentations": result.plan.estimated_augmented_images,
                        "val_ratio": self.options.val_ratio, "seed": self.options.seed,
                    },
                )
            except Exception as exc:
                # A history-index permission problem must not turn a completed dataset into a failed export.
                (result.output_dir / "history_warning.txt").write_text(str(exc), encoding="utf-8")
        return result
