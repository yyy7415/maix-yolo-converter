from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from maix_yolo_converter.annotation.models import AnnotationProject, ClassSpec, Detection, ImageRecord, ObjectTrack, SequenceSpec, TrackFrame
from maix_yolo_converter.config import AppSettings
from maix_yolo_converter.presentation.pages.annotation import AnnotationPage


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_annotation_page_builds_without_optional_model_dependencies(app, tmp_path: Path):
    settings = AppSettings(output_dir=str(tmp_path / "outputs"))
    page = AnnotationPage(settings, tmp_path / "settings.yaml")
    assert page.tabs.count() == 3
    assert not page.api_enabled.isChecked()
    page.close()


def test_confirmed_classes_fill_canvas_class_selector(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    cls = ClassSpec("cat", "a cat")
    page.project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    page._load_classes()
    assert page.class_combo.count() == 1
    assert page.class_combo.currentData() == cls.class_id
    page.close()


def test_service_does_not_construct_clip_without_references(app, tmp_path: Path, monkeypatch):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[ClassSpec("cat", "a cat")])

    def fail_clip(*_args, **_kwargs):
        raise AssertionError("CLIP must remain optional")

    monkeypatch.setattr("maix_yolo_converter.presentation.pages.annotation.ClipReferenceFilter", fail_clip)
    service = page._make_service(False)
    assert service.reference_filter is None
    page.close()


def test_task_failure_uses_specific_task_name(app, tmp_path: Path, monkeypatch):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    captured = []
    monkeypatch.setattr("maix_yolo_converter.presentation.pages.annotation.QMessageBox.warning", lambda _parent, title, message: captured.append((title, message)))
    page.current_task_name = "模型准备"
    page._task_failed("安全模型不可用")
    assert captured == [("模型准备失败", "安全模型不可用")]
    assert page.annotation_status.text().startswith("模型准备失败")
    page.close()


def test_beginner_ui_hides_advanced_controls_by_default(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    assert page.class_section.isHidden()
    assert page.setup_advanced_panel.isHidden()
    assert page.review_advanced_panel.isHidden()
    assert not page.advanced_toggle.isChecked()
    assert page.workflow_primary_btn.text() == "请选择图片"
    page.close()


def test_chinese_class_description_generates_english_prompt_without_manual_input(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.source_edit.setText(str(tmp_path / "images")); (tmp_path / "images").mkdir()
    page.output_edit.setText(str(tmp_path / "out"))
    page._add_class_row("球", "这是一个粉蓝色小球")
    classes = page._classes_from_table()
    assert classes[0].name == "球"
    assert classes[0].text_prompt == "a small pink and blue ball"
    assert classes[0].prompt_mode == "auto"
    assert page.class_table.item(0, 2).text() == "已自动翻译"
    page.close()


def test_advanced_manual_prompt_is_preserved_until_auto_restore(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page._add_class_row("球", "粉色球", prompt="a custom pink sphere", prompt_mode="manual", translation_backend="manual")
    assert page._classes_from_table()[0].text_prompt == "a custom pink sphere"
    page.class_table.setCurrentCell(0, 0); page._restore_auto_prompt()
    item = page._classes_from_table()[0]
    assert item.text_prompt == "a pink ball" and item.prompt_mode == "auto"
    page.close()


def test_workflow_only_reveals_action_for_current_stage(app, tmp_path: Path):
    image = tmp_path / "a.jpg"
    from PIL import Image
    Image.new("RGB", (100, 80), "white").save(image)
    cls = ClassSpec("球", "a ball")
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    record = ImageRecord(str(image), 100, 80, "a", sequence_id="seq")
    project.images = [record]; project.sequences = [SequenceSpec("seq", ["a"], "序列 1")]
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml"); page.project = project
    page._refresh_class_combo(); page._refresh_sequences(); page._refresh_image_list()
    assert page.workflow_primary_btn.text() == "请在图片上画框"
    assert not page.candidate_action_btn.isHidden()
    assert page.review_filter_widget.isHidden()
    assert not page.edit_toolbar_widget.isHidden()
    assert page.undo_btn.isVisibleTo(page.edit_toolbar_widget)
    assert page.redo_btn.isVisibleTo(page.edit_toolbar_widget)
    assert page.delete_box_btn.isVisibleTo(page.edit_toolbar_widget)
    assert not page.delete_box_btn.isEnabled()
    record.detections = [Detection(cls.class_id, 1, 1, 20, 20, 1)]
    page._refresh_workflow()
    assert page.workflow_primary_btn.text() == "开始自动跟踪本段"
    assert page.review_filter_widget.isHidden()
    page.close()


def test_primary_tracking_action_combines_seed_and_propagation(app, tmp_path: Path, monkeypatch):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    record = ImageRecord("a.jpg", 100, 80, "a", detections=[Detection("ball", 1, 1, 10, 10, 1)])
    page.project = AnnotationProject("src", "out", images=[record])
    calls = []
    monkeypatch.setattr(page, "_current_record", lambda: record)
    monkeypatch.setattr(page, "_current_track", lambda: None)
    monkeypatch.setattr(page, "_set_track_seed", lambda: ObjectTrack("seq", "ball"))
    monkeypatch.setattr(page, "_propagate_track", lambda: calls.append("propagate"))
    page._workflow_primary_action()
    assert calls == ["propagate"]
    page.close()


@pytest.mark.parametrize("width,height", [(1100, 700), (1600, 900)])
def test_annotation_page_builds_at_target_sizes(app, tmp_path: Path, width: int, height: int):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.resize(width, height); page.show(); app.processEvents()
    assert page.width() == width and page.height() == height
    assert page.review_advanced_panel.isHidden()
    assert page.setup_advanced_panel.isHidden()
    page.close()


def _multi_sequence_project(tmp_path: Path) -> AnnotationProject:
    cls = ClassSpec("球", "a ball", class_id="ball")
    project = AnnotationProject(str(tmp_path), str(tmp_path / "out"), classes_confirmed=True, classes=[cls])
    counts = (1, 43, 129, 28)
    for sequence_index, count in enumerate(counts, start=1):
        sequence_id = f"seq-{sequence_index}"
        fingerprints = []
        for frame_index in range(count):
            fingerprint = f"{sequence_id}-{frame_index}"
            fingerprints.append(fingerprint)
            project.images.append(ImageRecord(str(tmp_path / f"{fingerprint}.jpg"), 100, 80, fingerprint, sequence_id=sequence_id))
        project.sequences.append(SequenceSpec(sequence_id, fingerprints, f"序列 {sequence_index}"))
    first = project.images[0]
    first.detections = [Detection("ball", 1, 1, 20, 20, 1, source="sam2", track_id="track-1")]
    project.tracks = [ObjectTrack("seq-1", "ball", track_id="track-1", frames=[TrackFrame(0, first.fingerprint, (1, 1, 20, 20), .9)], review_status="accepted")]
    return project


def test_switching_sequence_resets_track_filter_and_shows_all_frames(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.project = _multi_sequence_project(tmp_path)
    page._refresh_class_combo(); page._refresh_sequences(); page._activate_current_sequence(reset_filter=True)
    page.filter_combo.setCurrentText("轨迹关键帧"); app.processEvents()
    assert page.image_list.count() == 1

    expected = (43, 129, 28, 1)
    for sequence_index, count in zip((1, 2, 3, 0), expected):
        page.sequence_combo.setCurrentIndex(sequence_index); app.processEvents()
        assert page.filter_combo.currentText() == "当前序列"
        assert page.image_list.count() == count
        assert page.canvas.record is not None
        assert page.canvas.record.sequence_id == f"seq-{sequence_index + 1}"
        assert f"共 {count} 张" in page.annotation_status.text()
    page.close()


@pytest.mark.parametrize("mode", ["轨迹关键帧", "轨迹异常"])
def test_incompatible_hidden_track_filter_falls_back_to_current_sequence(app, tmp_path: Path, mode: str):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.project = _multi_sequence_project(tmp_path)
    page._refresh_sequences(); page.sequence_combo.setCurrentIndex(1); page._activate_current_sequence(reset_filter=True)
    page.filter_combo.setCurrentText(mode); app.processEvents()
    assert page.filter_combo.currentText() == "当前序列"
    assert page.image_list.count() == 43
    page.close()


def test_track_ready_keeps_key_frame_review_filter(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    project = _multi_sequence_project(tmp_path); page.project = project
    track = project.tracks[0]; track.review_status = "unreviewed"
    page._refresh_sequences(); page._activate_current_sequence(reset_filter=True)
    page._track_ready(track); app.processEvents()
    assert page.filter_combo.currentText() == "轨迹关键帧"
    assert page.image_list.count() == 1
    page.close()


def test_scan_summary_distinguishes_total_images_and_sequence_counts(app, tmp_path: Path):
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    page.project = _multi_sequence_project(tmp_path)
    assert page._scan_summary_text("已扫描") == "已扫描 201 张图片，分为 4 段（各段 1 / 43 / 129 / 28 帧）"
    page.close()


def _review_page(tmp_path: Path) -> tuple[AnnotationPage, ObjectTrack, TrackFrame]:
    page = AnnotationPage(AppSettings(), tmp_path / "settings.yaml")
    project = _multi_sequence_project(tmp_path)
    track = project.tracks[0]; track.review_status = "needs_review"
    frame = track.frames[0]; frame.review_status = "needs_review"; frame.quality_flags = ["area_jump"]
    page.project = project; page.project_path = tmp_path / "project.json"
    page._refresh_class_combo(); page._refresh_sequences(); page._activate_current_sequence(reset_filter=True)
    return page, track, frame


def test_review_canvas_displays_editable_track_frame_without_copying_label(app, tmp_path: Path):
    page, track, frame = _review_page(tmp_path)
    record = page._current_record(); assert record is not None
    original_labels = list(record.detections)
    assert page.canvas.track_edit_mode and page.canvas.track_detection is not None
    assert page.canvas.track_detection.box == frame.box
    assert not page.frame_review_widget.isHidden()
    page.canvas.apply_box_coordinates(2, 3, 20, 21)
    assert record.detections == original_labels
    assert page.correct_frame_btn.isEnabled() and not page.confirm_frame_btn.isEnabled()
    page.close()


def test_confirm_frame_reduces_pending_anomaly_count(app, tmp_path: Path):
    page, track, frame = _review_page(tmp_path)
    page._confirm_current_frame()
    assert frame.review_status == "accepted"
    assert frame.quality_flags == ["area_jump"]
    assert track.flagged_frames == []
    page.close()


def test_correct_frame_upserts_seed_and_starts_local_propagation(app, tmp_path: Path, monkeypatch):
    page, track, frame = _review_page(tmp_path)
    calls = []
    monkeypatch.setattr(page, "_propagate_track", lambda local_seed_frame=None: calls.append(local_seed_frame))
    page.canvas.apply_box_coordinates(5, 6, 20, 21)
    page._correct_current_frame()
    assert len(track.seeds) == 1 and track.seeds[0].is_correction
    assert track.seeds[0].box == (5, 6, 25, 27)
    assert calls == [frame.frame_index]
    page.close()


def test_target_invisible_is_safely_excluded_not_negative(app, tmp_path: Path, monkeypatch):
    page, track, frame = _review_page(tmp_path)
    monkeypatch.setattr("maix_yolo_converter.presentation.pages.annotation.QMessageBox.question", lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes)
    record = page._current_record(); assert record is not None
    page._reject_current_frame()
    assert frame.review_status == "rejected" and frame.box is None
    assert record.excluded_reason == "target_not_visible" and not record.true_negative
    assert track.flagged_frames == []
    page.close()
