from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton

from maix_yolo_converter.annotation.models import AnnotationProject, ClassSpec, ImageRecord
from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.history import HistoryRecord, HistoryRegistry
from maix_yolo_converter.presentation.pages.annotation import AnnotationPage
from maix_yolo_converter.presentation.pages.history import HistoryPage


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_history_dataset_expansion_action_emits_selected_record(app, tmp_path: Path):
    output = tmp_path / "dataset"; output.mkdir()
    data_yaml = output / "data.yaml"; data_yaml.write_text("names: [ball]\n", encoding="utf-8")
    registry = HistoryRegistry(tmp_path / "history.json", [tmp_path])
    record = registry.create_success("dataset", "base", output, data_yaml=str(data_yaml))
    page = HistoryPage(registry)
    received = []
    page.datasetExpansionRequested.connect(received.append)
    button = page.findChild(QPushButton, "history_expand_dataset")
    assert button is not None
    button.click()
    assert received and received[0].record_id == record.record_id
    page.close()


def test_annotation_expansion_forks_project_and_locks_base_classes(app, tmp_path: Path):
    output = tmp_path / "base_dataset"; output.mkdir()
    image = tmp_path / "source" / "ball.jpg"; image.parent.mkdir()
    Image.new("RGB", (32, 24), "red").save(image)
    project = AnnotationProject(
        str(image.parent), str(tmp_path / "out"), "ball_project",
        classes=[ClassSpec("球", "a ball", class_id="ball")], classes_confirmed=True,
        images=[ImageRecord(str(image), 32, 24, "base-fingerprint")],
    )
    snapshot = output / "annotation_project.json"; project.save(snapshot)
    data_yaml = output / "data.yaml"; data_yaml.write_text("names: [球]\n", encoding="utf-8")
    record = HistoryRecord("dataset", "base", str(output), data_yaml=str(data_yaml))
    page = AnnotationPage(AppSettings(output_dir=str(tmp_path / "managed")), tmp_path / "settings.yaml")

    page.start_dataset_expansion(record)

    assert page.project is not project
    assert page.project.parent_project_id == project.project_id
    assert page.project.base_dataset_yaml == str(data_yaml.resolve())
    assert page.project.base_image_fingerprints == ["base-fingerprint"]
    assert page.project.settings["base_class_count"] == 1
    assert page.project_path.is_file() and page.project_path != snapshot
    assert not bool(page.class_table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable)
    page.close()
