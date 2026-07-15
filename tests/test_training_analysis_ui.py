import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from maix_yolo_converter.presentation.pages.training_analysis import TrainingAnalysisPage


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_training_analysis_page_loads_metrics_findings_and_history(app, tmp_path: Path):
    root = tmp_path / "maix_yolo_workspace" / "cards"
    (root / "workspace.json").parent.mkdir(parents=True)
    (root / "workspace.json").write_text("{}", encoding="utf-8")
    run = root / "training" / "yolov8" / "001"
    run.mkdir(parents=True)
    header = "epoch,time,train/box_loss,val/box_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
    rows = [f"{i},{i * 10},{1-i*.02},{1-i*.01},.8,.86,.9,{.5+i*.01}" for i in range(12)]
    (run / "results.csv").write_text(header + "\n".join(rows), encoding="utf-8")
    page = TrainingAnalysisPage()
    page.finish_run(run, root, "yolov8")
    app.processEvents()
    assert page.metric_labels["epoch"].text() == "12"
    assert page.metric_labels["recall"].text() == "0.860"
    assert page.findings_layout.count() >= 1
    assert page.history_table.rowCount() == 1
    page.smooth_check.setChecked(True)
    app.processEvents()
    assert page.metrics_chart.chart().series()


def test_training_analysis_emits_current_best_model(app, tmp_path: Path):
    run = tmp_path / "training" / "yolo11" / "003"
    best = run / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    (run / "results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,0.9\n", encoding="utf-8")
    received = []
    page = TrainingAnalysisPage()
    page.bestModelAvailable.connect(lambda path, yolo_type, selected_run: received.append((path, yolo_type, selected_run)))

    page.finish_run(run, tmp_path, "yolo11")

    assert received == [(str(best), "yolo11", run)]


def test_dependency_banner_offers_install(app):
    page = TrainingAnalysisPage()
    page.set_dependency_status({"numpy": False, "matplotlib": True, "Pillow": False})
    assert page.dependency_banner.isHidden() is False
    assert "numpy" in page.dependency_text.text()
    assert page.install_button.isEnabled()
