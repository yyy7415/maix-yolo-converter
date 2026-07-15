from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from maix_yolo_converter.annotation import (
    AnnotationProject, CancellationToken, ClassSpec, Detection, ExportCancelled,
    ExportOptions, ImageRecord, YoloDatasetExporter, build_export_plan,
)
from maix_yolo_converter.annotation.augmentation import specialized_detection_augmentations
from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.history import HistoryRegistry
from maix_yolo_converter.pretrained_models import PretrainedModelManager


def _image(path: Path, size=(100, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


def _approved_project(tmp_path: Path, count: int = 3) -> AnnotationProject:
    cls = ClassSpec("球", "a ball", class_id="ball")
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    project.settings["sequence_tracking_enabled"] = True
    for index in range(count):
        path = _image(tmp_path / f"{index}.jpg")
        project.images.append(ImageRecord(
            str(path), 100, 80, str(index), [Detection("ball", 10, 10, 30, 30, .9)],
            review_status="approved",
        ))
    return project


def test_export_plan_counts_target_not_visible_as_safe_exclusion(tmp_path: Path):
    project = _approved_project(tmp_path)
    hidden = ImageRecord(str(_image(tmp_path / "hidden.jpg")), 100, 80, "hidden", excluded_reason="target_not_visible")
    project.images.append(hidden)
    plan = build_export_plan(project, ExportOptions(include_augmentations=False))
    assert plan.estimated_original_images == 3
    assert plan.safe_excluded_target_not_visible == 1
    assert plan.unreviewed_images == 0
    assert plan.excluded_uncertain == 0
    assert plan.estimated_output_images == 3


def test_export_plan_can_scope_incremental_project_to_new_fingerprints(tmp_path: Path):
    project = _approved_project(tmp_path, 4)
    project.base_dataset_yaml = str(tmp_path / "base" / "data.yaml")
    project.base_image_fingerprints = ["0", "1"]
    plan = build_export_plan(project, ExportOptions(include_augmentations=False, include_fingerprints=("2", "3")))
    assert plan.estimated_original_images == 2
    assert plan.excluded_out_of_scope == 2
    assert {item.fingerprint for item in plan.records} == {"2", "3"}


def test_export_cancel_cleans_only_new_incomplete_directory(tmp_path: Path):
    project = _approved_project(tmp_path, 4)
    keep = Path(project.output_root) / "old_dataset"; keep.mkdir(parents=True)
    token = CancellationToken()

    def progress(value):
        if value.processed_images >= 1: token.cancel()

    with pytest.raises(ExportCancelled):
        YoloDatasetExporter(include_augmentations=False).export(project, progress, token)
    assert keep.is_dir()
    assert [path for path in Path(project.output_root).iterdir() if path.name.startswith("dataset_")] == []


def test_augmentations_are_yielded_and_closed_one_at_a_time(tmp_path: Path):
    path = _image(tmp_path / "large.jpg")
    detection = Detection("ball", 10, 10, 30, 30, .9)
    iterator = specialized_detection_augmentations(path, [detection], 100, 80)
    first = next(iterator)
    assert first.image.getbbox()
    second = next(iterator)
    with pytest.raises(ValueError): first.image.getbbox()
    assert second.image.getbbox()
    iterator.close()
    with pytest.raises(ValueError): second.image.getbbox()


def test_history_registry_survives_restart_and_rename(tmp_path: Path):
    index = tmp_path / "history.json"; output = tmp_path / "dataset"; output.mkdir()
    registry = HistoryRegistry(index, [tmp_path])
    record = registry.create_success("dataset", "球 · 数据集", output, data_yaml=str(output / "data.yaml"))
    restarted = HistoryRegistry(index)
    assert restarted.scan()[0].record_id == record.record_id
    restarted.rename(record.record_id, "球数据集 v1")
    assert HistoryRegistry(index).scan()[0].display_name == "球数据集 v1"
    assert json.loads((output / "run_record.json").read_text(encoding="utf-8"))["display_name"] == "球数据集 v1"


def test_model_manager_uses_official_then_configured_mirror(tmp_path: Path):
    settings = AppSettings(
        yolo_model_cache_dir=str(tmp_path / "models"),
        yolo_download_mirror_template="https://mirror.test/{filename}",
    )
    manager = PretrainedModelManager(settings)
    urls = manager._urls(manager.spec("yolov8"))
    assert urls[0].startswith("https://github.com/ultralytics/assets/")
    assert urls[1] == "https://mirror.test/yolov8n.pt"
