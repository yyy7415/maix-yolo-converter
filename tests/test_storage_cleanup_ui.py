from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox, QScrollArea

from maix_yolo_converter.presentation.storage_cleanup_dialog import StorageCleanupDialog
from maix_yolo_converter.storage_cleanup import (
    CleanupItem, CleanupPlan, CleanupProgress, CleanupResult,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _plan() -> CleanupPlan:
    return CleanupPlan("plan", "2026-07-14T00:00:00+08:00", (
        CleanupItem("cache", "普通缓存", "不会删除模型", "clear_roots", ("R:\\fixture-cache",), 3, 1024),
        CleanupItem("docker", "Docker 暂存", "可以重新生成", "clear_docker", ("R:\\fixture-docker",), 2, 2048),
    ))


def test_cleanup_dialog_defaults_and_emits_selected_items(app):
    dialog = StorageCleanupDialog()
    dialog.set_plan(_plan())
    assert set(dialog._selected_ids()) == {"cache", "docker"}
    assert "3.00 KB" in dialog.summary.text()
    emitted = []
    dialog.startRequested.connect(emitted.append)
    dialog.start_btn.click()
    assert emitted == [["cache", "docker"]]
    assert dialog.running
    assert all(not checkbox.isEnabled() for checkbox in dialog.checkboxes.values())
    dialog.set_progress(CleanupProgress(1, 2, "Docker 暂存", "R:\\fixture-docker", 2048))
    assert "2.00 KB" in dialog.progress_label.text()
    dialog.set_running(False)
    dialog.accept()


def test_cleanup_dialog_result_exposes_report_and_data_root(app, tmp_path):
    report = tmp_path / "cleanup.json"
    report.write_text("{}", encoding="utf-8")
    dialog = StorageCleanupDialog()
    dialog.set_plan(_plan())
    result = CleanupResult(
        "plan", "start", "end", ("cache",), ("cache",), ("docker",), (), 4096, str(report), False,
    )
    dialog.set_result(result)
    assert "4.00 KB" in dialog.summary.text()
    assert dialog.open_report_btn.isVisible() is False  # Not shown until the dialog itself is visible.
    assert dialog.open_report_btn.property("reportPath") == str(report)
    assert dialog.cancel_btn.text() == "关闭"
    dialog.close()


def test_main_window_has_cleanup_entry_and_blocks_while_busy(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.presentation.state import FeatureRegistry
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    assert window.cleanup_cache_btn.text() == "清理缓存"
    assert FeatureRegistry.search("cleanup")[0].focus_target == "cleanup_cache_btn"
    warnings = []
    original_running = window._has_running_tasks
    monkeypatch.setattr(window, "_has_running_tasks", lambda: True)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window._open_cleanup_dialog()
    assert warnings and "正在运行" in warnings[0]
    assert window.cleanup_dialog is None
    monkeypatch.setattr(window, "_has_running_tasks", original_running)
    window.close()


def test_settings_cleanup_row_does_not_overflow_at_minimum_size(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.presentation.state import PageId
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(1100, 700)
    window.show()
    window._switch_workspace_page(PageId.SETTINGS)
    for _ in range(3):
        app.processEvents()
    scrolls = [
        item for item in window.findChildren(QScrollArea)
        if item.objectName() == "ResponsiveScrollPage" and item.isVisibleTo(window)
    ]
    assert scrolls and all(item.horizontalScrollBar().maximum() == 0 for item in scrolls)
    assert window.cleanup_cache_btn.isVisibleTo(window)
    window.close()
