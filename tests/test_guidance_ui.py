from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from maix_yolo_converter.guides import GuideProgress, GuideRegistry
from maix_yolo_converter.presentation.pages.guide import GuidePage
from maix_yolo_converter.presentation.state import FeatureRegistry, PageId


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_guide_page_search_and_progress_status(app):
    values = {"training": GuideProgress("training", 1, "in_progress").to_dict()}
    page = GuidePage(GuideRegistry(), values)
    page.search_edit.setText("OOM")
    assert page.list.count() >= 1
    assert "训练" in page.list.item(0).text() or "排查" in page.list.item(0).text()
    page.show_guide("training")
    assert page.current and page.current.guide_id == "training"
    assert "进行中" in page.category.text()
    page.close()


def test_every_builtin_guide_anchor_resolves_without_executing_tasks(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    for guide in window.guide_registry.all():
        for step in guide.steps:
            window._navigate_guide_page(step.page_id)
            target = window._resolve_guidance_anchor(step.page_id, step.anchor)
            assert target is not None, f"missing anchor {guide.guide_id}:{step.anchor}"
    assert window.thread is None and window.train_thread is None
    assert window.annotation_page.task_thread is None and window.annotation_page.export_thread is None
    window.close()


def test_coach_overlay_keyboard_pause_and_missing_anchor_fallback(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow(); window.show(); app.processEvents()
    window.guidance.start("quick_start", restart=True)
    QTest.qWait(80)
    assert window.guidance.overlay.isVisibleTo(window)
    assert window.guidance.current_index == 0
    QTest.keyClick(window.guidance.overlay, Qt.Key.Key_Right)
    QTest.qWait(80)
    assert window.guidance.current_index == 1
    QTest.keyClick(window.guidance.overlay, Qt.Key.Key_Escape)
    assert not window.guidance.overlay.isVisible()
    assert window.settings.guide_progress["quick_start"]["status"] == "in_progress"

    original = window.guidance.resolve_anchor
    window.guidance.resolve_anchor = lambda _page, _anchor: None
    window.guidance.start("quick_start", restart=True)
    QTest.qWait(80)
    assert window.guidance.overlay.isVisibleTo(window)
    assert not window.guidance.overlay._target_rect.isValid()
    window.guidance.resolve_anchor = original
    window.guidance.skip(); window.close()


def test_first_run_is_shown_once_and_f1_reopens_help(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAIX_DISABLE_ONBOARDING", raising=False)
    monkeypatch.setenv("MAIX_YOLO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MAIX_YOLO_DATA_ROOT", str(tmp_path / "app_data"))
    from maix_yolo_converter.presentation.setup_wizard import EnvironmentSetupDialog
    monkeypatch.setattr(EnvironmentSetupDialog, "_start_probe", lambda self: None)
    from maix_yolo_converter.ui import MainWindow

    first = MainWindow(); first.show(); QTest.qWait(1400)
    assert first.environment_dialog is not None and first.environment_dialog.isVisible()
    setup_dialog = first.environment_dialog
    setup_dialog.reject()
    for _ in range(100):
        if not setup_dialog.is_busy:
            break
        QTest.qWait(50)
    first.settings.environment_setup_completed = True
    first.guidance.start("quick_start"); QTest.qWait(240)
    assert first.guidance.overlay.isVisibleTo(first)
    first.guidance.skip()
    assert first.settings.onboarding_completed
    first.close()

    second = MainWindow(); second.show(); second.activateWindow(); second.setFocus(); QTest.qWait(900)
    assert not second.guidance.overlay.isVisible()
    QTest.keyClick(second, Qt.Key.Key_F1); app.processEvents()
    assert second.current_page == PageId.GUIDE
    second.close()


def test_feature_search_includes_error_guides():
    item = FeatureRegistry.search("找不到 best.pt")[0]
    assert item.page_id == PageId.GUIDE and item.guide_id == "conversion"


def test_contextual_next_actions_follow_training_and_conversion_state(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.train_data_edit.clear(); window.train_model_edit.clear()
    window._refresh_training_next_action()
    assert "数据集" in window.training_next_action.title_label.text()
    window.train_data_edit.setText(str(tmp_path / "data.yaml"))
    assert "权重" in window.training_next_action.title_label.text()
    window.train_model_edit.setText(str(tmp_path / "yolo11n.pt"))
    assert "开始训练" in window.training_next_action.title_label.text()

    window.model_path_edit.clear(); window.calib_dir_edit.clear()
    assert "模型" in window.conversion_next_action.title_label.text()
    window.model_path_edit.setText(str(tmp_path / "best.pt"))
    assert "校准" in window.conversion_next_action.title_label.text()
    window.calib_dir_edit.setText(str(tmp_path / "calibration"))
    assert "转换前检查" in window.conversion_next_action.title_label.text()
    assert window.thread is None and window.train_thread is None
    window.close()


def test_deep_probe_requires_explicit_confirmation_and_has_stable_anchor(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from PySide6.QtWidgets import QMessageBox
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    assert window.deep_probe_btn.objectName() == "deep_environment_probe"
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    window._start_deep_environment_probe()
    assert not window.environment_state.busy
    assert window.deep_probe_btn.isEnabled()
    window.close()


def test_1100_by_700_keeps_guide_navigation_and_help_visible(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow(); window.settings.onboarding_completed = True
    window.resize(1100, 700); window.show(); app.processEvents()
    assert window.nav_buttons_by_page[PageId.GUIDE].isVisibleTo(window)
    assert window.help_button.isVisibleTo(window)
    assert window.theme_combo.mapTo(window.nav_panel, window.theme_combo.rect().bottomLeft()).y() <= window.nav_panel.height()
    window._switch_workspace_page(PageId.GUIDE); app.processEvents()
    assert window.guide_page.width() > 0 and window.guide_page.height() > 0
    window.close()


def test_coach_target_scrolls_into_view_and_overlay_stays_bounded(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.settings.onboarding_completed = True
    window.resize(1100, 700)
    window.show()
    app.processEvents()
    window.guidance.start("quick_start", restart=True)
    QTest.qWait(120)

    overlay = window.guidance.overlay
    assert window.home_page.verticalScrollBar().value() > 0
    assert overlay.rect().contains(overlay.card.geometry())
    assert overlay._target_rect.isValid()
    assert overlay.rect().contains(overlay._target_rect)
    viewport = window.home_page.viewport()
    viewport_top_left = overlay.mapFromGlobal(viewport.mapToGlobal(viewport.rect().topLeft()))
    viewport_rect = QRect(viewport_top_left, viewport.size())
    assert viewport_rect.contains(overlay._target_rect)

    window.guidance.skip()
    window.close()
