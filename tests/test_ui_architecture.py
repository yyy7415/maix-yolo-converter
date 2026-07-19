from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QFrame, QScrollArea

from maix_yolo_converter.presentation.search import FeatureSearchDialog
from maix_yolo_converter.presentation.state import FeatureRegistry, PageId
from maix_yolo_converter.presentation.theme import theme_tokens
from maix_yolo_converter.presentation.widgets import CollapsibleContextPanel, icon
from maix_yolo_converter.presentation.pages.nodes import RecommendationItem
from maix_yolo_converter.onnx_utils import parse_onnx
from tests.helpers import create_yolov8_like_onnx


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_public_ui_exports_are_compatible():
    from maix_yolo_converter.presentation.app import MainWindow as PresentationWindow
    from maix_yolo_converter.ui import MainWindow, run_app

    assert MainWindow is PresentationWindow
    assert callable(run_app)


def test_feature_registry_searches_chinese_and_english():
    assert FeatureRegistry.search("节点")[0].page_id == PageId.NODES
    assert FeatureRegistry.search("docker")[0].page_id == PageId.SETTINGS
    assert FeatureRegistry.search("追加图片")[0].page_id == PageId.ANNOTATION
    assert FeatureRegistry.search("合并训练集")[0].page_id == PageId.HISTORY
    assert FeatureRegistry.search("incremental dataset")[0].page_id == PageId.HISTORY
    assert FeatureRegistry.search("not-a-feature") == []


def test_theme_and_svg_resources_are_available():
    assert theme_tokens("night")["primary"] == "#2dd4bf"
    assert theme_tokens("day")["bg"] == "#f5f0e6"
    assert not icon("home").isNull()
    assert not icon("search").isNull()


def test_search_keyboard_navigation(app):
    dialog = FeatureSearchDialog()
    selected = []
    dialog.featureSelected.connect(selected.append)
    dialog.search_edit.setText("epochs")
    assert dialog.results.count() >= 1
    event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(dialog.search_edit, event)
    dialog._activate_current()
    assert selected[0].page_id == PageId.TRAINING


def test_context_panel_auto_and_manual_behavior(app):
    panel = CollapsibleContextPanel(QLabel("context"))
    panel.apply_window_width(1366)
    assert not panel.expanded
    panel.apply_window_width(1920)
    assert panel.expanded
    panel.toggle_button.click()
    assert not panel.expanded
    panel.apply_window_width(1920)
    assert not panel.expanded


def test_main_window_registers_pages_and_navigates(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    assert window.workspace.count() == 10
    assert set(window.page_widgets) == set(PageId)
    assert window.current_page == PageId.HOME
    window._switch_workspace_page(PageId.NODES)
    assert window.current_page == PageId.NODES
    assert window.workspace.currentWidget() is window.page_widgets[PageId.NODES]
    window.close()


def test_context_panel_omits_redundant_summary_and_flow_cards(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    object_names = {frame.objectName() for frame in window.context_panel.findChildren(QFrame)}
    assert "ObjectSummaryCard" not in object_names
    assert "FlowCard" not in object_names
    assert "StatusCard" in object_names
    assert "QuickCard" in object_names

    window.model_path_edit.setText(str(tmp_path / "model.onnx"))
    window._refresh_status_card()
    assert "model.onnx" in window.home_page.model_value.text()
    assert window.top_device_chip.text().startswith("设备：")
    assert window.top_backend_chip.text().startswith("后端：")
    window.close()


@pytest.mark.parametrize("width,height", [(1100, 700), (1366, 768), (1600, 900), (1920, 1080)])
def test_window_builds_at_supported_sizes(app, tmp_path, monkeypatch, width, height):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(width, height)
    window.show()
    app.processEvents()
    assert window.workspace.currentWidget() is not None
    if width < 1440:
        assert not window.context_panel.expanded
    window.close()


@pytest.mark.parametrize("width", [1100, 1366, 1600, 1707])
def test_wrapped_labels_are_never_vertically_clipped(app, tmp_path, monkeypatch, width):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(width, 820)
    window.show()
    for page_id in PageId:
        window._switch_workspace_page(page_id)
        window.wrapped_label_controller.refresh_all()
        app.processEvents()
        window.wrapped_label_controller.refresh_all()
        app.processEvents()
        clipped = []
        for label in window.findChildren(QLabel):
            if not label.isVisibleTo(window) or not label.wordWrap() or label.width() <= 0:
                continue
            required = label.heightForWidth(label.width())
            if required > label.height() + 1:
                clipped.append((label.objectName(), label.text(), label.size(), required))
        assert not clipped, f"{page_id.value}: {clipped}"
    window.close()


@pytest.mark.parametrize("theme", ["night", "day"])
@pytest.mark.parametrize("width", [1100, 1366, 1600])
def test_epoch_advice_expands_to_show_full_text(app, tmp_path, monkeypatch, theme, width):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window._set_theme_mode(theme, save=False)
    window.resize(width, 820)
    window.show()
    window._switch_workspace_page(PageId.TRAINING)
    window.epoch_advice_label.setText(
        "建议 20–60 轮，推荐 50；patience=8。训练集约 150 张，属于小数据集，"
        "建议优先检查过拟合。建议仅供参考。"
    )
    for _ in range(3):
        app.processEvents()
        window.wrapped_label_controller.refresh_all()
    label = window.epoch_advice_label
    assert label.height() >= label.heightForWidth(label.width())
    assert label.minimumHeight() == label.heightForWidth(label.width())
    window.close()


def test_compact_headers_use_short_text_and_preserve_full_tooltips(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(1366, 820)
    window.show()
    app.processEvents()
    assert window.workspace_label.text() == "WORKSPACE"
    assert window.search_button.text() == "查找功能"
    assert window.nav_buttons_by_page[PageId.NODES].text() == "节点"
    assert window.search_button.toolTip() == "查找功能（Ctrl+K）"
    assert window.nav_buttons_by_page[PageId.NODES].toolTip() == "节点检索与输出回填"

    window.resize(1600, 900)
    app.processEvents()
    assert window.workspace_label.text() == "WORKSPACE"

    window.resize(2048, 1190)
    app.processEvents()
    assert window.workspace_label.text() == "MAIX YOLO · DEPLOYMENT WORKSPACE"
    assert window.search_button.text() == "查找功能   Ctrl+K"
    assert window.nav_buttons_by_page[PageId.NODES].text() == "ONNX 节点"
    window.close()


def test_small_window_content_reflows_without_horizontal_overflow(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(1100, 700)
    window.show()
    for _ in range(3):
        app.processEvents()

    home = window.home_page
    assert home.horizontalScrollBar().maximum() == 0
    assert home.verticalScrollBar().maximum() > 0
    assert home._task_columns == 2
    home.verticalScrollBar().setValue(home.verticalScrollBar().maximum())
    app.processEvents()
    last_card = home._task_cards[-1]
    last_top = last_card.mapTo(home.viewport(), QPoint(0, 0)).y()
    assert last_top < home.viewport().height()
    assert last_top + last_card.height() <= home.viewport().height() + 1

    window._switch_workspace_page(PageId.CONVERT)
    app.processEvents()
    conversion_scroll = window.pipeline_splitter.parentWidget()
    while conversion_scroll is not None and not isinstance(conversion_scroll, QScrollArea):
        conversion_scroll = conversion_scroll.parentWidget()
    assert conversion_scroll is not None
    assert window.pipeline_splitter.orientation() == Qt.Orientation.Vertical
    assert conversion_scroll.horizontalScrollBar().maximum() == 0

    window._switch_workspace_page(PageId.NODES)
    app.processEvents()
    assert window.nodes_page._compact_layout
    assert window.nodes_page.sizeHint().width() <= window.workspace.width()
    assert window.nav_scroll.verticalScrollBar().maximum() > 0
    window.close()


def test_home_switches_to_one_column_below_content_breakpoint(app):
    from maix_yolo_converter.presentation.pages.home import HomePage

    page = HomePage()
    page.resize(720, 700)
    page.show()
    app.processEvents()
    assert page._task_columns == 1
    assert page.horizontalScrollBar().maximum() == 0
    page.close()


def test_form_scroll_pages_do_not_overflow_horizontally(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.resize(1366, 820)
    window.show()
    window._switch_workspace_page(PageId.TRAINING)
    for _ in range(3):
        app.processEvents()
    responsive_scrolls = [
        scroll for scroll in window.findChildren(QScrollArea)
        if scroll.objectName() == "ResponsiveScrollPage" and scroll.isVisibleTo(window)
    ]
    assert responsive_scrolls
    assert all(scroll.horizontalScrollBar().maximum() == 0 for scroll in responsive_scrolls)
    window.close()


def test_training_lifecycle_updates_stage_progress_and_clears_thread(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.training import TrainingResult
    from maix_yolo_converter.ui import MainWindow

    run = tmp_path / "runs" / "001"
    weights = run / "weights"
    weights.mkdir(parents=True)
    best = weights / "best.pt"
    best.write_bytes(b"best")
    log = run / "training.log"
    log.write_text("done", encoding="utf-8")
    result = TrainingResult(run, "command", log, best, None, [best], True, workspace_root=tmp_path)

    window = MainWindow()
    monkeypatch.setattr(window.training_analysis_page, "finish_run", lambda *_args: None)
    monkeypatch.setattr(window.history_page, "refresh", lambda: None)
    window._set_stage("训练中")
    window._set_progress_busy("训练中...")
    window._training_finished(result)

    assert window.stage_label.text() == "训练完成"
    assert window.stage_label.property("tone") == "success"
    assert window.progress_bar.maximum() == 100
    assert window.progress_bar.value() == 100
    assert window.progress_bar.format() == "训练完成"
    assert window.last_training_best == best
    assert window.use_best_btn.isEnabled()
    assert not window.training_result_banner.isHidden()
    assert "运行 001" in window.training_result_path_label.text()
    assert str(best.resolve()) in window.training_result_path_label.text()

    window.train_thread = object()
    window.train_worker = object()
    window._training_thread_finished()
    assert window.train_thread is None
    assert window.train_worker is None
    window.close()


def test_historical_training_restores_best_result_and_conversion_context(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.history import HistoryRecord
    from maix_yolo_converter.presentation.state import PageId
    from maix_yolo_converter.ui import MainWindow

    run = tmp_path / "training" / "yolo11" / "003"
    best = run / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    record = HistoryRecord(
        "training", "ball training 003", str(run), best_pt=str(best), yolo_type="yolo11",
        data_yaml=str(tmp_path / "data.yaml"), parameters={"imgsz": 320},
    )
    parsed = []
    conversions = []
    window = MainWindow()
    window.show()
    monkeypatch.setattr(window, "_on_model_selected", parsed.append)
    monkeypatch.setattr(window, "_start_conversion", lambda: conversions.append(True))

    window._history_use_training(record)
    assert window.last_training_best == best.resolve()
    assert window.last_training_yolo_type == "yolo11"
    assert window.training_result_banner.isVisibleTo(window)
    assert window.use_best_btn.isEnabled()

    window._use_best_for_conversion()
    assert window.current_page == PageId.CONVERT
    assert window.model_path_edit.text() == str(best.resolve())
    assert window.yolo_combo.currentText() == "yolo11"
    assert parsed == [str(best.resolve())]
    assert conversions == []
    window.close()


def test_analysis_run_selection_replaces_available_best_model(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    run = tmp_path / "training" / "yolo11" / "004"
    best = run / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    window = MainWindow()
    window._analysis_best_model_available(str(best), "yolo11", run)
    assert window.last_training_best == best.resolve()
    assert window.last_training_run == run.resolve()
    assert "运行 004 · yolo11" in window.training_result_path_label.text()

    window._analysis_best_model_available("", "yolo11", run)
    assert window.last_training_best is None
    assert window.training_result_banner.isHidden()
    assert not window.use_best_btn.isEnabled()
    window.close()


@pytest.mark.parametrize("cancelled,expected", [(False, "训练失败"), (True, "已取消")])
def test_training_failure_and_cancel_have_terminal_stage(app, tmp_path, monkeypatch, cancelled, expected):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    window.training_cancel_requested = cancelled
    window._set_stage("训练中")
    window._training_failed("stopped")
    assert window.stage_label.text() == expected
    assert window.train_start_btn.isEnabled()
    assert not window.train_cancel_btn.isEnabled()
    window.close()


def test_conversion_worker_failure_uses_prompt_action_dialog(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAIX_DISABLE_ONBOARDING", "1")
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow(); window.show(); app.processEvents()
    window._conversion_failed("pulsar2 build 无法使用 AX620E")
    QTest.qWait(50); app.processEvents()
    assert window.dialog_presenter.active_key == "conversion-task-failed"
    assert window.dialog_presenter._active is not None
    assert window.dialog_presenter._active[1].isVisible()
    window.dialog_presenter._active[1].close(); app.processEvents(); window.close()


def test_node_recommendation_shows_all_items_and_persistent_markers(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from maix_yolo_converter.ui import MainWindow

    window = MainWindow()
    info = parse_onnx(create_yolov8_like_onnx(tmp_path / "yolov8.onnx"))
    window._apply_onnx_info(info)
    assert window.output_names_source == "recommended"
    assert window.output_names_edit.text() == "/model.22/dfl/conv/Conv_output_0,/model.22/Sigmoid_output_0"
    window.device_combo.setCurrentText("MaixCAM")
    window.yolo_combo.setCurrentText("yolov8")
    window._recommend_output_names()
    app.processEvents()

    assert window.nodes_page.recommendation_count.text() == "2 / 2"
    cards = window.nodes_page.findChildren(RecommendationItem)
    assert len(cards) == 2
    marked_rows = [
        row for row in range(window.node_table.rowCount())
        if window.node_table.item(row, 0).text().startswith("推荐")
    ]
    assert len(marked_rows) == 2
    assert {window.node_table.item(row, 0).text() for row in marked_rows} == {"推荐 1", "推荐 2"}

    window.node_search_edit.setText("not-visible")
    cards[1].locateRequested.emit(window.current_recommendation.matched_nodes[1])
    app.processEvents()
    assert window.node_search_edit.text() == ""
    assert window._selected_node().index == window.current_recommendation.matched_nodes[1]
    assert len([
        row for row in range(window.node_table.rowCount())
        if window.node_table.item(row, 0).text().startswith("推荐")
    ]) == 2
    window.output_names_edit.selectAll()
    QTest.keyClicks(window.output_names_edit, "manual_output")
    assert window.output_names_source == "manual"
    window.close()
