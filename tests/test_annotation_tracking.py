from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from types import SimpleNamespace
from PIL import Image

from maix_yolo_converter.annotation import (
    AnnotationProject,
    AnnotationService,
    ClassSpec,
    Detection,
    FrameGeometryTransform,
    ImageRecord,
    ObjectTrack,
    SequenceSpec,
    TrackFrame,
    TrackSeed,
    TrackService,
    YoloDatasetExporter,
    frame_orientation,
    group_image_sequences,
    mask_to_bbox,
    score_track_frames,
    validate_english_prompts,
)
from maix_yolo_converter.annotation.yolo_backfill import YoloBackfillService
from maix_yolo_converter.annotation.sam2_backend import Sam2VideoBackend
from maix_yolo_converter.annotation.models import fingerprint_file


def make_image(path: Path, timestamp: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (100, 80), "white")
    if timestamp:
        exif = Image.Exif(); exif[36867] = timestamp
        image.save(path, exif=exif)
    else:
        image.save(path)
    return path


def make_sized_image(path: Path, size: tuple[int, int], timestamp: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "white"); exif = Image.Exif(); exif[36867] = timestamp
    image.save(path, exif=exif); return path


def test_exif_sequence_grouping_uses_two_second_gap(tmp_path: Path):
    paths = [
        make_image(tmp_path / "a.jpg", "2026:01:01 10:00:00"),
        make_image(tmp_path / "b.jpg", "2026:01:01 10:00:02"),
        make_image(tmp_path / "c.jpg", "2026:01:01 10:00:05"),
    ]
    records = [ImageRecord(str(path), 100, 80, str(index)) for index, path in enumerate(paths)]
    groups = group_image_sequences(records, 2.0)
    assert [len(item.image_fingerprints) for item in groups] == [2, 1]
    assert all(item.grouping_source == "exif" for item in groups)
    assert records[0].sequence_id == records[1].sequence_id != records[2].sequence_id


def test_sequence_grouping_splits_orientation_but_not_same_orientation_resolution(tmp_path: Path):
    paths = [
        make_sized_image(tmp_path / "p1.jpg", (300, 400), "2026:01:01 10:00:00"),
        make_sized_image(tmp_path / "p2.jpg", (307, 409), "2026:01:01 10:00:01"),
        make_sized_image(tmp_path / "l1.jpg", (400, 300), "2026:01:01 10:00:02"),
        make_sized_image(tmp_path / "l2.jpg", (800, 600), "2026:01:01 10:00:03"),
        make_sized_image(tmp_path / "p3.jpg", (300, 400), "2026:01:01 10:00:04"),
    ]
    records = [ImageRecord(str(path), *Image.open(path).size, str(index)) for index, path in enumerate(paths)]
    groups = group_image_sequences(records, 2.0)
    assert [len(item.image_fingerprints) for item in groups] == [2, 2, 1]
    assert [frame_orientation(records[index].width, records[index].height) for index in (0, 2, 4)] == ["portrait", "landscape", "portrait"]
    assert all("+orientation" in item.grouping_source for item in groups)


def test_rescan_migrates_seed_to_orientation_segment_and_clears_shape_error(tmp_path: Path):
    paths = [
        make_sized_image(tmp_path / "p1.jpg", (300, 400), "2026:01:01 10:00:00"),
        make_sized_image(tmp_path / "p2.jpg", (307, 409), "2026:01:01 10:00:01"),
        make_sized_image(tmp_path / "l1.jpg", (400, 300), "2026:01:01 10:00:02"),
    ]
    records = [ImageRecord(str(path), *Image.open(path).size, fingerprint_file(path), sequence_id="old") for path in paths]
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), images=records, sequences=[SequenceSpec("old", [item.fingerprint for item in records])])
    project.tracks = [ObjectTrack("old", "ball", seeds=[TrackSeed(1, records[1].fingerprint, (1, 2, 30, 40))], error="all input arrays must have the same shape")]
    AnnotationService(SimpleNamespace()).scan(project)
    assert [len(item.image_fingerprints) for item in project.sequences] == [2, 1]
    assert len(project.tracks) == 1
    assert project.tracks[0].sequence_id == project.sequences[0].sequence_id
    assert project.tracks[0].seeds[0].frame_index == 1 and project.tracks[0].error == ""


def test_rescan_splits_accepted_track_without_losing_labels(tmp_path: Path):
    paths = [
        make_sized_image(tmp_path / "p1.jpg", (300, 400), "2026:01:01 10:00:00"),
        make_sized_image(tmp_path / "p2.jpg", (300, 400), "2026:01:01 10:00:01"),
        make_sized_image(tmp_path / "l1.jpg", (400, 300), "2026:01:01 10:00:02"),
    ]
    records = [ImageRecord(str(path), *Image.open(path).size, fingerprint_file(path), sequence_id="old", review_status="approved") for path in paths]
    track = ObjectTrack("old", "ball", track_id="old-track", review_status="accepted")
    track.frames = [TrackFrame(index, record.fingerprint, (1, 2, 30, 40), .9, review_status="accepted") for index, record in enumerate(records)]
    for record in records:
        record.detections = [Detection("ball", 1, 2, 30, 40, .9, source="sam2", track_id=track.track_id)]
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), images=records, sequences=[SequenceSpec("old", [item.fingerprint for item in records])], tracks=[track])
    AnnotationService(SimpleNamespace()).scan(project)
    assert len(project.sequences) == 2 and len(project.tracks) == 2
    assert [len(item.frames) for item in project.tracks] == [2, 1]
    assert sum(len(item.detections) for item in project.images) == 3
    landscape = next(item for item in project.images if item.fingerprint == records[2].fingerprint)
    landscape_track = next(item for item in project.tracks if item.sequence_id == landscape.sequence_id)
    assert landscape.detections[0].track_id == landscape_track.track_id


def test_project_v1_migrates_without_losing_detections(tmp_path: Path):
    path = tmp_path / "v1.json"
    path.write_text(json.dumps({
        "format_version": 1, "source_dir": "src", "output_root": "out",
        "classes": [{"name": "球", "text_prompt": "a ball", "class_id": "ball"}],
        "images": [{"source_path": "a.jpg", "width": 100, "height": 80, "fingerprint": "a",
                    "detections": [{"class_id": "ball", "x1": 1, "y1": 2, "x2": 3, "y2": 4, "confidence": .8}]}],
    }, ensure_ascii=False), encoding="utf-8")
    project = AnnotationProject.load(path)
    assert project.format_version == 4
    assert project.images[0].detections[0].confidence == .8
    assert project.sequences == [] and project.tracks == []


def test_mask_to_bbox_keeps_one_sided_boundary_object():
    mask = np.zeros((8, 10), dtype=np.float32)
    mask[2:6, 0:3] = 1
    assert mask_to_bbox(mask, 100, 80) == pytest.approx((0, 20, 30, 60))


def test_quality_flags_full_frame_and_temporal_jumps():
    frames = [
        TrackFrame(0, "a", (10, 10, 20, 20), .9),
        TrackFrame(1, "b", (0, 0, 100, 80), .9),
        TrackFrame(2, "c", None, 0),
    ]
    score_track_frames(frames, {key: (100, 80) for key in "abc"})
    assert {"opposing_edges", "oversized_box", "area_jump"} <= set(frames[1].quality_flags)
    assert {"empty_mask", "track_break"} <= set(frames[2].quality_flags)


def test_frame_review_resolves_flags_without_losing_audit_reason():
    track = ObjectTrack("seq", "ball", frames=[
        TrackFrame(0, "a", (1, 1, 10, 10), .9, quality_flags=["area_jump"], review_status="needs_review"),
        TrackFrame(1, "b", None, 0, quality_flags=["empty_mask"], review_status="needs_review"),
    ], review_status="needs_review")
    TrackService.confirm_frame(track, "a")
    assert track.frames[0].review_status == "accepted"
    assert track.frames[0].quality_flags == ["area_jump"]
    assert len(track.flagged_frames) == 1
    TrackService.reject_frame(track, "b")
    assert track.frames[1].review_status == "rejected" and track.frames[1].box is None
    assert track.flagged_frames == [] and track.review_status == "unreviewed"


def test_correction_seed_is_upserted_per_frame():
    track = ObjectTrack("seq", "ball", frames=[TrackFrame(2, "a", (1, 1, 10, 10), .9)])
    TrackService.upsert_correction_seed(track, 2, "a", (2, 2, 11, 11))
    TrackService.upsert_correction_seed(track, 2, "a", (3, 3, 12, 12))
    assert len(track.seeds) == 1
    assert track.seeds[0].box == (3, 3, 12, 12) and track.seeds[0].is_correction


def test_local_propagation_preserves_manually_rejected_invisible_frame(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [TrackFrame(index, str(index), (10, 10, 20, 20), .9) for index in range(3)]
    TrackService.reject_frame(track, "1")
    TrackService(FakePropagation()).propagate_track(project, track, tmp_path / "project.json")
    middle = TrackService.frame_for(track, "1")
    assert middle is not None and middle.box is None and middle.review_status == "rejected"
    assert not middle.needs_review


def test_accept_track_removes_provisional_seed_from_rejected_frame(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [
        TrackFrame(0, "0", (10, 10, 20, 20), .9, review_status="accepted"),
        TrackFrame(1, "1", None, 0, review_status="rejected"),
        TrackFrame(2, "2", (12, 10, 22, 20), .9),
    ]
    project.images[1].detections = [Detection("ball", 1, 1, 5, 5, 1, source="track_seed", track_id=track.track_id)]
    TrackService.accept_track(project, track)
    assert project.images[1].detections == []
    assert len(project.images[0].detections) == 1 and len(project.images[2].detections) == 1


def test_invisible_frame_is_excluded_instead_of_exported_as_negative(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [
        TrackFrame(0, "0", (10, 10, 20, 20), .9, review_status="accepted"),
        TrackFrame(1, "1", None, 0, review_status="rejected"),
        TrackFrame(2, "2", (14, 10, 24, 20), .9, review_status="accepted"),
    ]
    TrackService.accept_track(project, track)
    data_yaml = YoloDatasetExporter().export(project)
    exported = list((data_yaml.parent / "images").rglob("*.jpg"))
    assert len(exported) == 2
    assert not project.images[1].true_negative and project.images[1].review_status == "unreviewed"


class FakePropagation:
    model_id = "fake/sam2"
    def prepare(self): pass
    def propagate(self, paths, seeds, progress=None, cancelled=None):
        if cancelled and cancelled(): raise RuntimeError("cancelled")
        return [TrackFrame(index, "", (10 + index, 10, 20 + index, 20), .9) for index, _ in enumerate(paths)]


def tracking_project(tmp_path: Path):
    paths = [make_image(tmp_path / f"{index}.jpg") for index in range(3)]
    cls = ClassSpec("球", "a small ball", class_id="ball")
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    project.images = [ImageRecord(str(path), 100, 80, str(index), sequence_id="seq") for index, path in enumerate(paths)]
    project.sequences = [SequenceSpec("seq", [str(index) for index in range(3)])]
    project.settings["sequence_tracking_enabled"] = True
    project.settings["specialized_augmentation"] = False
    track = ObjectTrack("seq", "ball", seeds=[TrackSeed(1, "1", (11, 10, 21, 20))])
    project.tracks = [track]
    return project, track


def test_track_service_propagates_and_accepts_in_bulk(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    service = TrackService(FakePropagation())
    service.propagate_track(project, track, tmp_path / "project.json")
    assert [item.image_fingerprint for item in track.frames] == ["0", "1", "2"]
    service.accept_track(project, track)
    assert track.review_status == "accepted"
    assert all(record.review_status == "approved" for record in project.images)
    assert all(record.detections[0].source == "sam2" for record in project.images)


def test_unconfirmed_tracks_and_implicit_empty_images_are_not_exported(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [TrackFrame(index, str(index), (10, 10, 20, 20), .9) for index in range(3)]
    project.images[0].true_negative = True
    with pytest.raises(ValueError, match="至少需要两张"):
        YoloDatasetExporter().export(project)
    TrackService.accept_track(project, track)
    data_yaml = YoloDatasetExporter().export(project)
    assert len(list((data_yaml.parent / "images").rglob("*.jpg"))) == 3


def test_detection_prompt_validation_no_longer_rejects_chinese_input_layer():
    validate_english_prompts([ClassSpec("球", "这是一个球")])
    validate_english_prompts([ClassSpec("球", "a small pink and blue toy ball")])
    with pytest.raises(ValueError, match="尚未生成"):
        validate_english_prompts([ClassSpec("球", "")])


def test_correction_seed_only_reruns_adjacent_interval(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [TrackFrame(index, str(index), (1, 1, 5, 5), .8) for index in range(3)]
    track.seeds.append(TrackSeed(2, "2", (12, 10, 22, 20), True))
    backend = FakePropagation(); service = TrackService(backend)
    service.propagate_track(project, track, tmp_path / "project.json", local_seed_frame=2)
    assert len(track.frames) == 3
    assert track.frames[0].box == (1, 1, 5, 5)
    assert track.frames[1].box == (10, 10, 20, 20)


class FakeYolo:
    model_id = "best.pt"
    def detect(self, _path, _classes):
        return [Detection("ball", 12, 10, 22, 20, .9, source="candidate")]


def test_yolo_backfill_auto_accepts_only_with_track_agreement(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.review_status = "accepted"
    track.frames = [
        TrackFrame(0, "0", (10, 10, 20, 20), .9, review_status="accepted"),
        TrackFrame(1, "1", None, 0),
        TrackFrame(2, "2", (14, 10, 24, 20), .9, review_status="accepted"),
    ]
    project.images[0].review_status = project.images[2].review_status = "approved"
    result = YoloBackfillService(FakeYolo()).backfill(project, tmp_path / "project.json")
    assert result["accepted"] == 1
    assert project.images[1].detections[0].source == "yolo_sam2_agreement"


def test_sequence_export_generates_blur_and_boundary_training_variants(tmp_path: Path):
    project, track = tracking_project(tmp_path)
    track.frames = [TrackFrame(index, str(index), (10, 10, 25, 25), .9) for index in range(3)]
    TrackService.accept_track(project, track)
    project.settings["specialized_augmentation"] = True
    data_yaml = YoloDatasetExporter().export(project)
    report = json.loads((data_yaml.parent / "reports" / "summary.json").read_text(encoding="utf-8"))
    assert report["augmented_train_images"] == 4
    assert {"MotionBlur", "GaussianBlur", "boundary_translation"} <= set(report["augmentation_profile"])


def test_sam2_backend_uses_bounded_windows_and_cpu_state_storage(tmp_path: Path):
    paths = [make_image(tmp_path / f"w{index}.jpg") for index in range(8)]
    sessions = []

    class Processor:
        def init_video_session(self, video, **kwargs):
            session = SimpleNamespace(num_frames=len(video), kwargs=kwargs, seed=0)
            sessions.append(session); return session
        def add_inputs_to_inference_session(self, session, frame_idx, **_kwargs): session.seed = frame_idx

    class Model:
        def to(self, **_kwargs): return self
        def propagate_in_video_iterator(self, session, start_frame_idx, reverse=False, **_kwargs):
            order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, session.num_frames)
            for index in order:
                mask = torch.zeros((1, 1, 8, 10)); mask[:, :, 2:5, 2:5] = 1
                yield SimpleNamespace(frame_idx=index, pred_masks=mask, object_score_logits=torch.tensor([4.0]))

    backend = Sam2VideoBackend(require_cuda=False, window_size=3)
    backend._processor = Processor(); backend._model = Model(); backend._torch = torch; backend._device = "cpu"
    frames = backend.propagate(paths, [TrackSeed(0, "0", (20, 20, 50, 50))])
    assert len(frames) == 8 and all(item.box for item in frames)
    assert max(item.num_frames for item in sessions) <= 3
    assert all(item.kwargs["video_storage_device"] == "cpu" and item.kwargs["inference_state_device"] == "cpu" for item in sessions)


def test_frame_geometry_transform_round_trip_and_letterbox():
    transform = FrameGeometryTransform.create(3000, 4000, 1024)
    assert transform.resized_width == 768 and transform.resized_height == 1024
    assert transform.pad_x == 128 and transform.pad_y == 0
    original = (1, 2, 2999, 3999)
    restored = transform.from_working_box(transform.to_working_box(original))
    assert restored == pytest.approx(original, abs=1e-6)
    image = Image.new("RGB", (3000, 4000), "white")
    assert transform.prepare_image(image).size == (1024, 1024)


def test_sam2_normalizes_same_orientation_mixed_resolutions(tmp_path: Path):
    paths = [
        make_sized_image(tmp_path / "a.jpg", (300, 400), "2026:01:01 10:00:00"),
        make_sized_image(tmp_path / "b.jpg", (307, 409), "2026:01:01 10:00:01"),
    ]
    sessions, submitted_boxes = [], []

    class Processor:
        target_size = 64
        def init_video_session(self, video, **kwargs):
            assert {item.size for item in video} == {(64, 64)}
            session = SimpleNamespace(num_frames=len(video), kwargs=kwargs); sessions.append(session); return session
        def add_inputs_to_inference_session(self, session, frame_idx, input_boxes=None, **_kwargs):
            submitted_boxes.append((frame_idx, input_boxes))

    class Model:
        def to(self, **_kwargs): return self
        def propagate_in_video_iterator(self, session, start_frame_idx, reverse=False, **_kwargs):
            order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, session.num_frames)
            for index in order:
                mask = torch.zeros((1, 1, 8, 8)); mask[:, :, 2:6, 2:6] = 1
                yield SimpleNamespace(frame_idx=index, pred_masks=mask, object_score_logits=torch.tensor([4.0]))

    backend = Sam2VideoBackend(require_cuda=False, window_size=3)
    backend._processor = Processor(); backend._model = Model(); backend._torch = torch; backend._device = "cpu"
    frames = backend.propagate(paths, [TrackSeed(0, "0", (30, 40, 90, 120))])
    assert len(frames) == 2 and all(item.box for item in frames)
    expected = FrameGeometryTransform.create(300, 400, 64).to_working_box((30, 40, 90, 120))
    assert submitted_boxes[0][1][0][0] == pytest.approx(expected)


def test_sam2_rejects_unregrouped_mixed_orientation_with_chinese_error(tmp_path: Path):
    paths = [
        make_sized_image(tmp_path / "p.jpg", (300, 400), "2026:01:01 10:00:00"),
        make_sized_image(tmp_path / "l.jpg", (400, 300), "2026:01:01 10:00:01"),
    ]

    class Processor:
        target_size = 64
        def init_video_session(self, *_args, **_kwargs): raise AssertionError("不应建立混合方向会话")

    backend = Sam2VideoBackend(require_cuda=False)
    backend._processor = Processor(); backend._model = SimpleNamespace(to=lambda **_kwargs: backend._model); backend._torch = torch; backend._device = "cpu"
    with pytest.raises(ValueError, match="横屏和竖屏.*重新扫描"):
        backend.propagate(paths, [TrackSeed(0, "0", (1, 1, 10, 10))])
