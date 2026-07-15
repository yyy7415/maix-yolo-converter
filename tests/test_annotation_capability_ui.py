from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from maix_yolo_converter.annotation.capabilities import (
    AnnotationCapabilitySnapshot,
    AnnotationCapabilityStatus,
    CAPABILITY_ROLES,
)
from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.presentation.pages.annotation import AnnotationPage


def _status(capability, state, detail=""):
    return AnnotationCapabilityStatus(capability, state, CAPABILITY_ROLES[capability], detail, f"D:/models/{capability}")


def test_annotation_capability_panel_is_compact_and_explains_model_roles(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    snapshot = AnnotationCapabilitySnapshot(
        python_executable="D:/env/python.exe",
        python_version="3.11.15",
        torch_version="2.5.1+cu121",
        cuda_available=True,
        cuda_devices=("Test GPU",),
        capabilities={
            "grounding_dino": _status("grounding_dino", "installed_unverified"),
            "sam2": _status("sam2", "verified"),
            "clip": _status("clip", "not_required"),
            "translation": _status("translation", "installed_unverified"),
            "vision_api": _status("vision_api", "not_configured"),
        },
        report_path=str(tmp_path / "report.json"),
    )
    page._capabilities_ready(snapshot)
    page.resize(1100, 700); page.show(); app.processEvents()
    assert page.height() == 700
    assert not page.capability_details.isVisible()
    assert "SAM2：已验证可用" in page.capability_overview_label.text()
    assert "种子框" in page.capability_rows["sam2"][1].text()
    assert "不是目标检测器" in page.capability_rows["clip"][1].text()
    assert "Test GPU" in page.capability_python_label.text()
    page.close()


def test_capability_panel_only_offers_preparation_for_missing_models(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    snapshot = AnnotationCapabilitySnapshot(
        python_executable="D:/env/python.exe",
        capabilities={
            "grounding_dino": _status("grounding_dino", "model_missing"),
            "sam2": _status("sam2", "cuda_unavailable"),
            "clip": _status("clip", "not_required"),
            "translation": _status("translation", "installed_unverified"),
            "vision_api": _status("vision_api", "not_configured"),
        },
    )
    page._capabilities_ready(snapshot)
    assert page.capability_prepare_btn.isEnabled()
    assert not page.capability_rows["grounding_dino"][2].isEnabled()
    assert not page.capability_rows["sam2"][2].isEnabled()
    assert page.capability_rows["clip"][2].isEnabled()
    page.close(); app.processEvents()
