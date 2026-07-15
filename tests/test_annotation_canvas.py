from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from maix_yolo_converter.annotation.canvas_geometry import (
    CanvasViewport, handle_points, hit_test_handle, move_int_box, normalize_int_box, resize_int_box,
)
from maix_yolo_converter.annotation.models import ClassSpec, Detection, ImageRecord
from maix_yolo_converter.presentation.pages.annotation import AnnotationCanvas


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_viewport_round_trip_and_cursor_anchored_zoom():
    viewport = CanvasViewport(); viewport.configure(4000, 3000, 1000, 800, True)
    vx, vy = viewport.image_to_view(1234, 567)
    assert viewport.view_to_image(vx, vy) == pytest.approx((1234, 567))
    before = viewport.view_to_image(321, 234, clip=False)
    viewport.set_scale(viewport.scale * 2, 321, 234)
    assert viewport.view_to_image(321, 234, clip=False) == pytest.approx(before)


def test_integer_box_normalization_clipping_and_one_pixel_minimum():
    assert normalize_int_box((20.4, 10.4, -2, 10.4), 100, 80) == (0, 10, 20, 11)
    assert normalize_int_box((100, 80, 100, 80), 100, 80) == (99, 79, 100, 80)


@pytest.mark.parametrize("handle", ["nw", "n", "ne", "e", "se", "s", "sw", "w"])
def test_all_eight_handles_are_hit_testable(handle):
    point = handle_points((10, 20, 90, 70))[handle]
    assert hit_test_handle((10, 20, 90, 70), *point) == handle


def test_resize_crosses_opposite_edge_and_switches_active_handle():
    box, handle = resize_int_box((10, 10, 30, 30), "w", 40, 20, 100, 100)
    assert box == (30, 10, 40, 30)
    assert handle == "e"
    box, handle = resize_int_box((10, 10, 30, 30), "nw", 40, 50, 100, 100)
    assert box == (30, 30, 40, 50)
    assert handle == "se"


def test_keyboard_move_clamps_without_changing_size():
    assert move_int_box((2, 3, 12, 13), -10, -10, 100, 100) == (0, 0, 10, 10)
    assert move_int_box((90, 90, 100, 100), 10, 10, 100, 100) == (90, 90, 100, 100)


def _canvas(tmp_path: Path, app) -> tuple[AnnotationCanvas, ImageRecord, ClassSpec]:
    path = tmp_path / "large.png"; Image.new("RGB", (4000, 3000), "white").save(path)
    cls = ClassSpec("球", "a ball")
    record = ImageRecord(str(path), 4000, 3000, "one")
    canvas = AnnotationCanvas(); canvas.resize(800, 600); canvas.set_record(record, [cls]); canvas.active_class_id = cls.class_id
    return canvas, record, cls


def test_canvas_transaction_undo_redo_delete_and_new_action_clears_future(app, tmp_path: Path):
    canvas, record, cls = _canvas(tmp_path, app)
    canvas.add_detection(Detection(cls.class_id, 10, 20, 30, 40, 1))
    assert len(record.detections) == 1
    canvas.undo(); assert record.detections == []
    canvas.redo(); assert len(record.detections) == 1
    canvas.delete_selected()  # redo intentionally clears selection
    canvas.selected = 0; canvas.delete_selected(); assert record.detections == []
    canvas.undo(); assert len(record.detections) == 1
    canvas.add_detection(Detection(cls.class_id, 50, 50, 60, 60, 1))
    assert not canvas._future


def test_coordinate_edit_is_integer_transaction_and_switch_image_clears_history(app, tmp_path: Path):
    canvas, record, cls = _canvas(tmp_path, app)
    canvas.add_detection(Detection(cls.class_id, 1.2, 2.6, 10.2, 12.1, 1)); canvas.apply_box_coordinates(101, 202, 1, 1)
    assert record.detections[0].box == (101, 202, 102, 203)
    canvas.undo(); assert record.detections[0].box == (1, 3, 10, 12)
    other = ImageRecord(record.source_path, 4000, 3000, "two")
    canvas.set_record(other, [cls]); assert not canvas._history and not canvas._future


def test_arrow_keys_move_one_or_ten_original_pixels_at_100_percent(app, tmp_path: Path):
    canvas, record, cls = _canvas(tmp_path, app)
    canvas.add_detection(Detection(cls.class_id, 100, 100, 200, 200, 1)); canvas.set_zoom(1.0)
    canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert record.detections[0].box == (101, 100, 201, 200)
    canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier))
    assert record.detections[0].box == (101, 110, 201, 210)


def test_zoom_limits_and_fit(app, tmp_path: Path):
    canvas, _record, _cls = _canvas(tmp_path, app)
    canvas.set_zoom(99); assert canvas.viewport.scale == 16
    canvas.fit_to_window(); assert canvas.viewport.scale == pytest.approx(0.2)


def test_track_overlay_edits_are_undoable_without_touching_training_labels(app, tmp_path: Path):
    canvas, record, cls = _canvas(tmp_path, app)
    record.detections = [Detection(cls.class_id, 1, 2, 11, 12, 1, source="manual")]
    overlay = Detection(cls.class_id, 100, 200, 300, 400, .8, source="sam2_preview", track_id="track")
    canvas.set_track_overlay(overlay, "needs_review", "球 0.80 · 面积突变", "track")
    canvas.apply_box_coordinates(110, 210, 200, 200)
    assert canvas.track_box_dirty
    assert canvas.track_detection.box == (110, 210, 310, 410)
    assert record.detections[0].box == (1, 2, 11, 12)
    canvas.undo()
    assert canvas.track_detection.box == (100, 200, 300, 400)
    assert not canvas.track_box_dirty


def test_empty_track_overlay_accepts_new_manual_box_without_creating_label(app, tmp_path: Path):
    canvas, record, cls = _canvas(tmp_path, app)
    canvas.set_track_overlay(None, "needs_review", "球 0.00 · 未找到目标", "track")
    canvas.add_detection(Detection(cls.class_id, 10, 20, 30, 40, 1, source="manual", track_id="track"))
    assert canvas.track_detection is not None
    assert canvas.track_box_dirty
    assert record.detections == []
