from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4


ReviewStatus = Literal["unreviewed", "approved", "rejected"]
TrackReviewStatus = Literal["unreviewed", "accepted", "rejected", "needs_review"]
TrackFrameStatus = Literal["unreviewed", "accepted", "rejected", "needs_review"]
FindingSeverity = Literal["info", "warning", "error"]
TrackQualityFlag = Literal[
    "empty_mask",
    "low_mask_score",
    "low_similarity",
    "area_jump",
    "centroid_jump",
    "track_break",
    "opposing_edges",
    "oversized_box",
    "appearance_drift",
]
PROJECT_FORMAT_VERSION = 4


@dataclass
class ClassSpec:
    name: str
    text_prompt: str
    class_id: str = field(default_factory=lambda: uuid4().hex)
    reference_images: list[str] = field(default_factory=list)
    similarity_threshold: float = 0.25
    source_description: str = ""
    prompt_mode: Literal["auto", "manual"] = "manual"
    translation_backend: Literal["glossary", "ctranslate2", "manual"] = "manual"

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("类别名称不能为空")
        if not self.text_prompt.strip():
            raise ValueError(f"类别 {self.name!r} 的文本提示词不能为空")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("示例图相似度阈值必须在 0 到 1 之间")


@dataclass
class Detection:
    class_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    similarity: float | None = None
    source: str = "grounding_dino"
    manually_edited: bool = False
    track_id: str = ""

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class ReviewFinding:
    code: str
    message: str
    severity: FindingSeverity = "warning"
    detection_index: int | None = None
    provider: str = ""


@dataclass
class ImageRecord:
    source_path: str
    width: int
    height: int
    fingerprint: str
    detections: list[Detection] = field(default_factory=list)
    candidate_detections: list[Detection] = field(default_factory=list)
    review_status: ReviewStatus = "unreviewed"
    findings: list[ReviewFinding] = field(default_factory=list)
    error: str = ""
    processed: bool = False
    true_negative: bool = False
    sequence_id: str = ""
    captured_at: str = ""
    excluded_reason: str = ""

    @property
    def has_api_risk(self) -> bool:
        return any(item.severity in {"warning", "error"} for item in self.findings)


@dataclass
class SequenceSpec:
    sequence_id: str
    image_fingerprints: list[str]
    name: str = ""
    started_at: str = ""
    ended_at: str = ""
    grouping_source: str = "exif"


@dataclass
class TrackSeed:
    frame_index: int
    image_fingerprint: str
    box: tuple[float, float, float, float]
    is_correction: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class TrackFrame:
    frame_index: int
    image_fingerprint: str
    box: tuple[float, float, float, float] | None = None
    mask_score: float = 0.0
    similarity: float | None = None
    quality_flags: list[TrackQualityFlag] = field(default_factory=list)
    review_status: TrackFrameStatus = "unreviewed"

    @property
    def needs_review(self) -> bool:
        return self.review_status == "needs_review" or (
            self.review_status == "unreviewed" and bool(self.quality_flags)
        )


@dataclass
class ObjectTrack:
    sequence_id: str
    class_id: str
    track_id: str = field(default_factory=lambda: uuid4().hex)
    seeds: list[TrackSeed] = field(default_factory=list)
    frames: list[TrackFrame] = field(default_factory=list)
    review_status: TrackReviewStatus = "unreviewed"
    model_id: str = ""
    run_id: str = field(default_factory=lambda: uuid4().hex)
    error: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def flagged_frames(self) -> list[TrackFrame]:
        return [item for item in self.frames if item.needs_review]


@dataclass
class AnnotationRun:
    kind: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    model_id: str = ""
    status: str = "completed"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnnotationProject:
    source_dir: str
    output_root: str
    name: str = "annotation_project"
    source_dirs: list[str] = field(default_factory=list)
    parent_project_id: str = ""
    base_dataset_yaml: str = ""
    base_dataset_record_id: str = ""
    base_image_fingerprints: list[str] = field(default_factory=list)
    project_id: str = field(default_factory=lambda: uuid4().hex)
    format_version: int = PROJECT_FORMAT_VERSION
    classes_confirmed: bool = False
    classes: list[ClassSpec] = field(default_factory=list)
    images: list[ImageRecord] = field(default_factory=list)
    sequences: list[SequenceSpec] = field(default_factory=list)
    tracks: list[ObjectTrack] = field(default_factory=list)
    runs: list[AnnotationRun] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    model_info: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def validate_for_annotation(self) -> None:
        if not self.classes_confirmed:
            raise ValueError("请先确认类别和提示词")
        if not self.classes:
            raise ValueError("至少需要一个类别")
        seen: set[str] = set()
        for item in self.classes:
            item.validate()
            key = item.name.strip().casefold()
            if key in seen:
                raise ValueError(f"类别名称重复：{item.name}")
            seen.add(key)

    @property
    def class_by_id(self) -> dict[str, ClassSpec]:
        return {item.class_id: item for item in self.classes}

    @property
    def image_by_fingerprint(self) -> dict[str, ImageRecord]:
        return {item.fingerprint: item for item in self.images}

    def save(self, path: Path) -> Path:
        if not self.source_dirs and self.source_dir:
            self.source_dirs = [self.source_dir]
        self.format_version = PROJECT_FORMAT_VERSION
        self.updated_at = datetime.now(timezone.utc).isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "AnnotationProject":
        data = json.loads(path.read_text(encoding="utf-8"))
        version = int(data.get("format_version") or 1)
        if version > PROJECT_FORMAT_VERSION:
            raise ValueError(f"标注项目版本 {version} 高于当前支持版本 {PROJECT_FORMAT_VERSION}")
        classes: list[ClassSpec] = []
        for raw in data.get("classes", []):
            item = dict(raw)
            if version < 3:
                prompt = str(item.get("text_prompt") or "")
                if any("\u3400" <= char <= "\u9fff" for char in prompt):
                    from .translation import glossary_prompt

                    item["source_description"] = prompt
                    item["prompt_mode"] = "auto"
                    generated = glossary_prompt(str(item.get("name") or ""), prompt)
                    item["text_prompt"] = generated or ""
                    item["translation_backend"] = "glossary" if generated else "manual"
                    if not generated:
                        data["classes_confirmed"] = False
                else:
                    item.setdefault("source_description", str(item.get("name") or ""))
                    item.setdefault("prompt_mode", "manual")
                    item.setdefault("translation_backend", "manual")
            classes.append(ClassSpec(**item))
        data["classes"] = classes
        if version < 4:
            source_dir = str(data.get("source_dir") or "")
            data.setdefault("source_dirs", [source_dir] if source_dir else [])
            data.setdefault("parent_project_id", "")
            data.setdefault("base_dataset_yaml", "")
            data.setdefault("base_dataset_record_id", "")
            data.setdefault("base_image_fingerprints", [])
        images: list[ImageRecord] = []
        for raw in data.get("images", []):
            item = dict(raw)
            item["detections"] = [Detection(**detection) for detection in item.get("detections", [])]
            item["candidate_detections"] = [
                Detection(**detection) for detection in item.get("candidate_detections", [])
            ]
            item["findings"] = [ReviewFinding(**finding) for finding in item.get("findings", [])]
            images.append(ImageRecord(**item))
        data["images"] = images
        data["sequences"] = [SequenceSpec(**item) for item in data.get("sequences", [])]
        tracks: list[ObjectTrack] = []
        for raw in data.get("tracks", []):
            item = dict(raw)
            item["seeds"] = [TrackSeed(**seed) for seed in item.get("seeds", [])]
            item["frames"] = [TrackFrame(**frame) for frame in item.get("frames", [])]
            tracks.append(ObjectTrack(**item))
        data["tracks"] = tracks
        data["runs"] = [AnnotationRun(**item) for item in data.get("runs", [])]
        data["format_version"] = PROJECT_FORMAT_VERSION
        return cls(**data)


def fingerprint_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
