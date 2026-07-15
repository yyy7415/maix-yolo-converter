from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

from maix_yolo_converter.annotation.models import (
    AnnotationProject, ClassSpec, Detection, ObjectTrack, TrackFrame, TrackSeed,
)
from maix_yolo_converter.annotation.service import AnnotationService


class NoopDetector:
    def detect(self, _image, _classes):
        return []


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path)


def test_v3_project_migrates_source_directory_to_v4(tmp_path: Path):
    source = tmp_path / "source"; source.mkdir()
    project = AnnotationProject(str(source), str(tmp_path / "out"), "balls")
    path = tmp_path / "project.json"; project.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["format_version"] = 3
    for key in ("source_dirs", "parent_project_id", "base_dataset_yaml", "base_dataset_record_id", "base_image_fingerprints"):
        data.pop(key, None)
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = AnnotationProject.load(path)
    assert loaded.format_version == 4
    assert loaded.source_dirs == [str(source)]


def test_append_directory_preserves_labels_tracks_and_skips_duplicate_content(tmp_path: Path):
    original = tmp_path / "original"
    addition = tmp_path / "addition"
    _image(original / "old.jpg", (255, 0, 0))
    _image(addition / "new.jpg", (0, 255, 0))
    shutil.copy2(original / "old.jpg", addition / "duplicate.jpg")
    service = AnnotationService(NoopDetector())
    project = AnnotationProject(str(original), str(tmp_path / "output"), "balls")
    cls = ClassSpec("球", "a ball", class_id="ball")
    project.classes = [cls]; project.classes_confirmed = True
    service.scan(project)
    old = project.images[0]
    old.detections = [Detection("ball", 1, 2, 10, 12, 1.0)]
    sequence = project.sequences[0]
    project.tracks = [ObjectTrack(
        sequence_id=sequence.sequence_id, class_id="ball", track_id="track",
        seeds=[TrackSeed(0, old.fingerprint, (1, 2, 10, 12), True)],
        frames=[TrackFrame(0, old.fingerprint, (1, 2, 10, 12), 1.0, 1.0, [], "accepted")],
        review_status="accepted",
    )]
    result = service.append_directory(project, addition)
    assert result.added == 1 and result.duplicates == 1 and result.unreadable == 0
    assert len(project.images) == 2
    assert project.image_by_fingerprint[old.fingerprint].detections[0].box == (1, 2, 10, 12)
    assert project.tracks and project.tracks[0].track_id == "track"
    assert project.tracks[0].frames[0].image_fingerprint == old.fingerprint
    assert str(addition.resolve()) in project.source_dirs


def test_append_same_filename_with_different_content_is_added(tmp_path: Path):
    original = tmp_path / "original"; addition = tmp_path / "addition"
    _image(original / "same.jpg", (1, 2, 3)); _image(addition / "same.jpg", (4, 5, 6))
    service = AnnotationService(NoopDetector())
    project = AnnotationProject(str(original), str(tmp_path / "output"))
    service.scan(project)
    result = service.append_directory(project, addition)
    assert result.added == 1 and result.duplicates == 0
    assert len({item.fingerprint for item in project.images}) == 2


def test_rescan_reads_all_sources_and_preserves_temporarily_missing_source(tmp_path: Path):
    original = tmp_path / "original"; addition = tmp_path / "addition"
    _image(original / "old.jpg", (1, 2, 3)); _image(addition / "new.jpg", (4, 5, 6))
    service = AnnotationService(NoopDetector())
    project = AnnotationProject(str(original), str(tmp_path / "output"))
    service.scan(project)
    service.append_directory(project, addition)
    fingerprints = {item.fingerprint for item in project.images}

    service.scan(project)
    assert {item.fingerprint for item in project.images} == fingerprints

    hidden = tmp_path / "addition-offline"
    addition.rename(hidden)
    service.scan(project)
    assert {item.fingerprint for item in project.images} == fingerprints
