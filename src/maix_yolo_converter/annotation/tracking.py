from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from .models import AnnotationProject, Detection, ObjectTrack, TrackFrame, TrackSeed


class TrackPropagationBackend(Protocol):
    model_id: str

    def prepare(self) -> None: ...

    def propagate(
        self,
        image_paths: Sequence[Path],
        seeds: Sequence[TrackSeed],
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> list[TrackFrame]: ...


class TrackAppearanceBackend(Protocol):
    def similarity(self, image_path: Path, box: tuple[float, float, float, float], class_spec: object) -> float | None: ...


@dataclass(frozen=True)
class TrackQualityConfig:
    min_mask_score: float = 0.35
    min_similarity: float = 0.20
    max_area_ratio: float = 2.0
    # Fast thrown objects can legitimately move far between sparse photos.
    max_centroid_distance: float = 0.45
    max_image_area: float = 0.60
    max_similarity_change: float = 0.25
    edge_tolerance: float = 2.0


def mask_to_bbox(mask: object, width: int, height: int) -> tuple[float, float, float, float] | None:
    """Convert a binary/logit mask to an exclusive XYXY box without rejecting edge clipping."""
    try:
        import numpy as np

        if hasattr(mask, "detach"):
            mask = mask.detach().float().cpu().numpy()
        values = np.asarray(mask)
        values = np.squeeze(values)
        if values.ndim != 2:
            raise ValueError(f"mask 必须是二维数组，实际为 {values.shape}")
        positive = values > 0
        ys, xs = np.nonzero(positive)
        if not len(xs):
            return None
        mask_height, mask_width = values.shape
        x1 = float(xs.min()) * width / mask_width
        y1 = float(ys.min()) * height / mask_height
        x2 = float(xs.max() + 1) * width / mask_width
        y2 = float(ys.max() + 1) * height / mask_height
        return max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
    except ImportError as exc:
        raise RuntimeError("mask 转换需要 numpy") from exc


def _box_metrics(box: tuple[float, float, float, float]) -> tuple[float, float, float]:
    x1, y1, x2, y2 = box
    return max(0.0, (x2 - x1) * (y2 - y1)), (x1 + x2) / 2, (y1 + y2) / 2


def score_track_frames(
    frames: list[TrackFrame], image_sizes: dict[str, tuple[int, int]], config: TrackQualityConfig | None = None
) -> list[TrackFrame]:
    config = config or TrackQualityConfig()
    previous: TrackFrame | None = None
    for frame in sorted(frames, key=lambda item: item.frame_index):
        flags: set[str] = set(frame.quality_flags)
        width, height = image_sizes[frame.image_fingerprint]
        if frame.box is None:
            flags.add("empty_mask")
            if previous and previous.box is not None:
                flags.add("track_break")
        else:
            area, cx, cy = _box_metrics(frame.box)
            if frame.mask_score < config.min_mask_score:
                flags.add("low_mask_score")
            if frame.similarity is not None and frame.similarity < config.min_similarity:
                flags.add("low_similarity")
            x1, y1, x2, y2 = frame.box
            touches_lr = x1 <= config.edge_tolerance and x2 >= width - config.edge_tolerance
            touches_tb = y1 <= config.edge_tolerance and y2 >= height - config.edge_tolerance
            if touches_lr or touches_tb:
                flags.add("opposing_edges")
            if area / max(1.0, width * height) > config.max_image_area:
                flags.add("oversized_box")
            if previous and previous.box is not None:
                old_area, old_cx, old_cy = _box_metrics(previous.box)
                ratio = area / max(old_area, 1e-6)
                if ratio > config.max_area_ratio or ratio < 1 / config.max_area_ratio:
                    flags.add("area_jump")
                    if "area_jump" not in previous.quality_flags: previous.quality_flags.append("area_jump")
                distance = math.hypot(cx - old_cx, cy - old_cy) / max(1.0, math.hypot(width, height))
                if distance > config.max_centroid_distance:
                    flags.add("centroid_jump")
                    if "centroid_jump" not in previous.quality_flags: previous.quality_flags.append("centroid_jump")
                if (
                    frame.similarity is not None and previous.similarity is not None
                    and abs(frame.similarity - previous.similarity) > config.max_similarity_change
                ):
                    flags.add("appearance_drift")
                    if "appearance_drift" not in previous.quality_flags: previous.quality_flags.append("appearance_drift")
        frame.quality_flags = sorted(flags)  # type: ignore[assignment]
        if flags and frame.review_status == "unreviewed":
            frame.review_status = "needs_review"
        previous = frame
    populated = [index for index, frame in enumerate(frames) if frame.box is not None]
    if populated:
        first, last = min(populated), max(populated)
        for index in range(first, last + 1):
            if frames[index].box is None:
                for flag in ("empty_mask", "track_break"):
                    if flag not in frames[index].quality_flags: frames[index].quality_flags.append(flag)  # type: ignore[arg-type]
                if frames[index].review_status != "rejected":
                    frames[index].review_status = "needs_review"
    for frame in frames:
        if frame.quality_flags and frame.review_status == "unreviewed": frame.review_status = "needs_review"
    return frames


class TrackService:
    def __init__(self, backend: TrackPropagationBackend, appearance_backend: TrackAppearanceBackend | None = None) -> None:
        self.backend = backend
        self.appearance_backend = appearance_backend
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @staticmethod
    def frame_for(track: ObjectTrack, image_fingerprint: str) -> TrackFrame | None:
        return next((item for item in track.frames if item.image_fingerprint == image_fingerprint), None)

    @staticmethod
    def refresh_review_status(track: ObjectTrack) -> None:
        if track.review_status in {"accepted", "rejected"}:
            return
        track.review_status = "needs_review" if track.flagged_frames else "unreviewed"

    @classmethod
    def confirm_frame(cls, track: ObjectTrack, image_fingerprint: str) -> TrackFrame:
        frame = cls.frame_for(track, image_fingerprint)
        if frame is None or frame.box is None:
            raise ValueError("当前轨迹帧没有可确认的目标框")
        frame.review_status = "accepted"
        cls.refresh_review_status(track)
        return frame

    @classmethod
    def reject_frame(cls, track: ObjectTrack, image_fingerprint: str) -> TrackFrame:
        frame = cls.frame_for(track, image_fingerprint)
        if frame is None:
            raise ValueError("当前图片不属于所选轨迹")
        frame.box = None
        frame.review_status = "rejected"
        cls.refresh_review_status(track)
        return frame

    @classmethod
    def upsert_correction_seed(
        cls, track: ObjectTrack, frame_index: int, image_fingerprint: str,
        box: tuple[float, float, float, float],
    ) -> TrackSeed:
        frame = cls.frame_for(track, image_fingerprint)
        if frame is None:
            raise ValueError("当前图片不属于所选轨迹")
        frame.box = box
        frame.review_status = "accepted"
        seed = TrackSeed(frame_index, image_fingerprint, box, True)
        existing = next((index for index, item in enumerate(track.seeds) if item.frame_index == frame_index), None)
        if existing is None:
            track.seeds.append(seed)
        else:
            track.seeds[existing] = seed
        cls.refresh_review_status(track)
        return seed

    def propagate_track(
        self,
        project: AnnotationProject,
        track: ObjectTrack,
        project_path: Path,
        progress: Callable[[int, int, str], None] | None = None,
        local_seed_frame: int | None = None,
    ) -> ObjectTrack:
        self._cancel.clear()
        sequence = next((item for item in project.sequences if item.sequence_id == track.sequence_id), None)
        if sequence is None:
            raise ValueError("轨迹所属序列不存在")
        if not track.seeds:
            raise ValueError("请先在一张清晰帧上设置种子框")
        records = project.image_by_fingerprint
        paths = [Path(records[value].source_path) for value in sequence.image_fingerprints]
        start, end = 0, len(paths) - 1
        if local_seed_frame is not None and len(track.seeds) > 1:
            other_indices = sorted(seed.frame_index for seed in track.seeds if seed.frame_index != local_seed_frame)
            previous = [value for value in other_indices if value < local_seed_frame]
            following = [value for value in other_indices if value > local_seed_frame]
            start = previous[-1] if previous else 0
            end = following[0] if following else len(paths) - 1
        selected_paths = paths[start:end + 1]
        rejected_frames = {
            item.image_fingerprint: item for item in track.frames if item.review_status == "rejected"
        }
        selected_seeds = [
            TrackSeed(
                seed.frame_index - start, seed.image_fingerprint, seed.box,
                seed.is_correction, seed.created_at,
            )
            for seed in track.seeds if start <= seed.frame_index <= end
        ]
        self.backend.prepare()
        try:
            propagated = self.backend.propagate(selected_paths, selected_seeds, progress, self._cancel.is_set)
            for frame in propagated:
                frame.frame_index += start
            if start > 0 or end < len(paths) - 1:
                merged = {item.frame_index: item for item in track.frames if not start <= item.frame_index <= end}
                merged.update({item.frame_index: item for item in propagated})
                track.frames = [merged[index] for index in sorted(merged)]
            else:
                track.frames = propagated
            for frame in track.frames:
                if 0 <= frame.frame_index < len(sequence.image_fingerprints):
                    frame.image_fingerprint = sequence.image_fingerprints[frame.frame_index]
                    rejected = rejected_frames.get(frame.image_fingerprint)
                    if rejected is not None:
                        frame.box = None
                        frame.quality_flags = list(rejected.quality_flags)
                        frame.review_status = "rejected"
                    if self.appearance_backend is not None and frame.box is not None:
                        class_spec = project.class_by_id.get(track.class_id)
                        if class_spec is not None:
                            frame.similarity = self.appearance_backend.similarity(
                                paths[frame.frame_index], frame.box, class_spec
                            )
            sizes = {value: (records[value].width, records[value].height) for value in sequence.image_fingerprints}
            score_track_frames(track.frames, sizes)
            track.model_id = self.backend.model_id
            track.review_status = "needs_review" if track.flagged_frames else "unreviewed"
            track.error = ""
        except Exception as exc:
            track.error = str(exc)
            project.save(project_path)
            raise
        project.save(project_path)
        return track

    @staticmethod
    def accept_track(project: AnnotationProject, track: ObjectTrack, accept_flagged: bool = False) -> None:
        if track.flagged_frames and not accept_flagged:
            track.review_status = "needs_review"
            raise ValueError(f"轨迹仍有 {len(track.flagged_frames)} 个异常帧，请修正或逐帧确认后再接受")
        records = project.image_by_fingerprint
        for record in project.images:
            record.detections = [item for item in record.detections if item.track_id != track.track_id]
        for frame in track.frames:
            record = records.get(frame.image_fingerprint)
            if record is None or frame.box is None or frame.review_status == "rejected":
                continue
            x1, y1, x2, y2 = frame.box
            record.detections.append(
                Detection(track.class_id, x1, y1, x2, y2, frame.mask_score, frame.similarity, "sam2", False, track.track_id)
            )
            frame.review_status = "accepted"
            record.review_status = "approved"
            record.processed = True
            record.excluded_reason = ""
        track.review_status = "accepted"

    @staticmethod
    def reject_track(project: AnnotationProject, track: ObjectTrack) -> None:
        for record in project.images:
            record.detections = [item for item in record.detections if item.track_id != track.track_id]
        for frame in track.frames:
            frame.review_status = "rejected"
        track.review_status = "rejected"
