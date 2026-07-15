from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from maix_yolo_converter.annotation import (
    AnnotationProject,
    AnnotationService,
    ClassSpec,
    Detection,
    ImageRecord,
    YoloDatasetExporter,
    box_iou,
    deterministic_split,
    non_max_suppression,
    select_risk_records,
    yolo_box,
)
from maix_yolo_converter.annotation.vision_api import OpenAICompatibleVisionBackend


def make_image(path: Path, size=(100, 80), color="white") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_geometry_and_nms():
    assert yolo_box((10, 10, 50, 30), 100, 50) == pytest.approx((0.3, 0.4, 0.4, 0.4))
    assert box_iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25 / 175)
    boxes = [
        Detection("cat", 0, 0, 10, 10, 0.9),
        Detection("cat", 1, 1, 10, 10, 0.8),
        Detection("dog", 1, 1, 10, 10, 0.7),
    ]
    assert len(non_max_suppression(boxes, 0.5)) == 2


def test_project_round_trip_preserves_stable_class_id(tmp_path: Path):
    cls = ClassSpec("cat", "a cat")
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    project.images = [ImageRecord("cat.jpg", 100, 80, "hash", [Detection(cls.class_id, 1, 2, 20, 30, 0.8)])]
    path = project.save(tmp_path / "project.json")
    loaded = AnnotationProject.load(path)
    assert loaded.classes[0].class_id == cls.class_id
    assert loaded.images[0].detections[0].class_id == cls.class_id


def test_deterministic_split_is_stable_and_has_both_sets():
    records = [ImageRecord(f"{index}.jpg", 20, 20, str(index)) for index in range(10)]
    first = deterministic_split(records)
    second = deterministic_split(list(reversed(records)))
    assert [item.fingerprint for item in first[0]] == [item.fingerprint for item in second[0]]
    assert len(first[0]) == 8
    assert len(first[1]) == 2


def test_yolo_export_handles_duplicate_names_and_empty_negative(tmp_path: Path):
    source = tmp_path / "source"
    one = make_image(source / "a" / "same.jpg")
    two = make_image(source / "b" / "same.jpg", color="gray")
    cls = ClassSpec("card", "playing card")
    project = AnnotationProject(str(source), str(tmp_path / "outputs"), classes_confirmed=True, classes=[cls])
    service = AnnotationService(FakeDetector(cls.class_id))
    service.scan(project)
    project.images[0].detections = [Detection(cls.class_id, 10, 10, 50, 50, 0.9)]
    project.images[0].processed = True
    project.images[1].detections = []
    project.images[1].processed = True
    data_yaml = YoloDatasetExporter().export(project)
    exported_images = list((data_yaml.parent / "images").rglob("*.jpg"))
    exported_labels = list((data_yaml.parent / "labels").rglob("*.txt"))
    assert len(exported_images) == 2
    assert len({item.name for item in exported_images}) == 2
    assert len(exported_labels) == 2
    assert any(not item.read_text(encoding="utf-8") for item in exported_labels)
    report = json.loads((data_yaml.parent / "reports" / "summary.json").read_text(encoding="utf-8"))
    assert report["empty_images"] == 1


class FakeDetector:
    def __init__(self, class_id: str, fail_name: str = "") -> None:
        self.class_id = class_id
        self.fail_name = fail_name

    def detect(self, image_path: Path, _classes):
        if image_path.name == self.fail_name:
            raise RuntimeError("synthetic failure")
        return [Detection(self.class_id, 1, 1, 10, 10, 0.8)]


def test_annotation_service_isolates_per_image_errors_and_resumes(tmp_path: Path):
    source = tmp_path / "images"
    make_image(source / "ok.jpg")
    make_image(source / "bad.jpg", color="gray")
    cls = ClassSpec("thing", "a thing")
    project = AnnotationProject(str(source), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    service = AnnotationService(FakeDetector(cls.class_id, "bad.jpg"))
    service.scan(project)
    path = tmp_path / "project.json"
    service.annotate(project, path)
    assert sum(item.processed for item in project.images) == 1
    assert sum(bool(item.error) for item in project.images) == 1
    resumed = AnnotationProject.load(path)
    assert sum(item.processed for item in resumed.images) == 1


def test_risk_selection_finds_empty_low_confidence_and_conflict():
    empty = ImageRecord("empty.jpg", 10, 10, "empty", processed=True)
    low = ImageRecord("low.jpg", 10, 10, "low", [Detection("a", 0, 0, 5, 5, 0.2)], processed=True)
    conflict = ImageRecord("conflict.jpg", 10, 10, "conflict", [Detection("a", 0, 0, 9, 9, 0.9), Detection("b", 0, 0, 9, 9, 0.9)], processed=True)
    selected = select_risk_records([empty, low, conflict], sample_ratio=0)
    assert {item.fingerprint for item in selected} == {"empty", "low", "conflict"}


def test_vision_api_parses_schema_and_retries(monkeypatch, tmp_path: Path):
    image = make_image(tmp_path / "image.jpg")
    response_body = {
        "choices": [{"message": {"content": json.dumps({
            "format_version": 1,
            "suggestions": [{"name": "card", "prompt": "playing card", "reason": "visible"}],
        })}}]
    }
    calls = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def read(self): return json.dumps(response_body).encode("utf-8")

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout, request.get_header("Authorization")))
        if len(calls) == 1:
            raise TimeoutError("retry me")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    backend = OpenAICompatibleVisionBackend("https://example.test/v1", "vision-model", "secret", timeout=3)
    suggestions = backend.suggest_classes([image])
    assert suggestions[0]["name"] == "card"
    assert len(calls) == 2
    assert calls[-1] == ("https://example.test/v1/chat/completions", 3, "Bearer secret")
