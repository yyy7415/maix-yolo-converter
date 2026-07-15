from __future__ import annotations

import copy
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QPointF, QRectF, QProcess, QSize, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...annotation.credentials import CredentialStore
from ...annotation.capabilities import (
    AnnotationCapabilityProbe,
    AnnotationCapabilitySnapshot,
    AnnotationCapabilityVerificationService,
    AnnotationModelPreparationService,
    CapabilityCancellationToken,
    CapabilityId,
    MODEL_DOWNLOAD_BYTES,
    require_capability,
)
from ...annotation.canvas_geometry import CanvasViewport, Handle, handle_points, hit_test_handle, move_int_box, normalize_int_box, resize_int_box
from ...annotation.dependencies import annotation_install_args, check_annotation_environment
from ...annotation.exporter import (
    DatasetExportService, ExportOptions, ExportProgress, ExportResult, build_export_plan,
    cleanup_incomplete_export, cleanup_legacy_incomplete_export, find_incomplete_exports,
    find_legacy_incomplete_exports,
)
from ...annotation.inference import ClipReferenceFilter, GroundingDinoBackend
from ...annotation.models import (
    AnnotationProject, ClassSpec, Detection, ImageRecord, ObjectTrack, SequenceSpec, TrackFrame, TrackSeed,
)
from ...annotation.sam2_backend import Sam2VideoBackend
from ...annotation.sequences import frame_orientation
from ...annotation.service import AnnotationService, AppendImagesResult, representative_images, select_risk_records
from ...annotation.tiled_detection import TiledDetectionBackend
from ...annotation.tracking import TrackService
from ...annotation.translation import (
    HybridPromptTranslator, LocalCTranslate2Backend, TranslationModelRequired,
    normalize_detection_prompt,
)
from ...annotation.workflow import AnnotationWorkflowController, AnnotationWorkflowStage
from ...annotation.yolo_backfill import UltralyticsYoloBackend, YoloBackfillService
from ...annotation.vision_api import OpenAICompatibleVisionBackend
from ...config import AppSettings, save_settings
from ...storage import ProjectStorageLayout, StoragePolicy
from ..annotation_workers import CapabilityProbeWorker, ExportWorker, TaskWorker
from ..widgets import NextActionBanner


BOX_COLORS = (QColor("#2dd4bf"), QColor("#60a5fa"), QColor("#f59e0b"), QColor("#f472b6"), QColor("#a78bfa"))
TRACK_SCOPED_FILTERS = {"轨迹关键帧", "轨迹异常"}
QUALITY_FLAG_LABELS = {
    "empty_mask": "未找到目标", "low_mask_score": "分割置信度低", "low_similarity": "外观不相似",
    "area_jump": "面积突变", "centroid_jump": "位置跳变", "track_break": "轨迹断裂",
    "opposing_edges": "框跨越整图", "oversized_box": "框面积异常", "appearance_drift": "外观漂移",
}


class AnnotationCanvas(QWidget):
    changed = Signal()
    selectionChanged = Signal(int)
    canUndoChanged = Signal(bool)
    canRedoChanged = Signal(bool)
    zoomChanged = Signal(float)
    selectedBoxChanged = Signal(object)
    trackBoxDirtyChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 280)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("标注框编辑画布")
        self.pixmap = QPixmap()
        self.record: ImageRecord | None = None
        self.classes: list[ClassSpec] = []
        self.selected = -1
        self.active_class_id = ""
        self._start: QPointF | None = None
        self._origin_box: tuple[float, float, float, float] | None = None
        self._action_snapshot: list[Detection] | None = None
        self._mode = ""
        self._active_handle: Handle | None = None
        self._pan_start: QPointF | None = None
        self._pan_origin = (0.0, 0.0)
        self._space_down = False
        self._cursor_image: tuple[int, int] | None = None
        self.viewport = CanvasViewport()
        self._fit_mode = True
        self._history: list[list[Detection]] = []
        self._future: list[list[Detection]] = []
        self._track_edit_mode = False
        self._track_detection: Detection | None = None
        self._track_original: Detection | None = None
        self._track_state = ""
        self._track_details = ""
        self._track_id = ""
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self.redo)
        QShortcut(QKeySequence.StandardKey.Delete, self, activated=self.delete_selected)

    def set_record(self, record: ImageRecord | None, classes: list[ClassSpec]) -> None:
        self.record = record
        self.classes = classes
        self.selected = -1
        self._history.clear()
        self._future.clear()
        self._track_edit_mode = False
        self._track_detection = None
        self._track_original = None
        self._track_state = ""
        self._track_details = ""
        self._track_id = ""
        self.pixmap = QPixmap(record.source_path) if record else QPixmap()
        self._fit_mode = True
        self._configure_viewport(True)
        self._emit_state()
        self.update()

    @property
    def track_detection(self) -> Detection | None:
        return self._track_detection

    @property
    def track_edit_mode(self) -> bool:
        return self._track_edit_mode

    @property
    def track_box_dirty(self) -> bool:
        return self._track_edit_mode and self._track_detection != self._track_original

    def set_track_overlay(
        self, detection: Detection | None, state: str, details: str = "", track_id: str = "",
    ) -> None:
        self._track_edit_mode = True
        self._track_detection = copy.deepcopy(detection)
        self._track_original = copy.deepcopy(detection)
        self._track_state = state
        self._track_details = details
        self._track_id = track_id
        self.selected = 0 if detection is not None else -1
        self._history.clear(); self._future.clear()
        self._emit_state(); self.update()

    def _editable_detections(self) -> list[Detection]:
        if self._track_edit_mode:
            return [self._track_detection] if self._track_detection is not None else []
        return self.record.detections if self.record else []

    def _replace_editable_detections(self, detections: list[Detection]) -> None:
        if self._track_edit_mode:
            self._track_detection = detections[0] if detections else None
        elif self.record is not None:
            self.record.detections = detections

    def _configure_viewport(self, fit: bool = False) -> None:
        width = self.record.width if self.record else 0
        height = self.record.height if self.record else 0
        self.viewport.configure(width, height, max(1, self.width()), max(1, self.height()), fit)

    def _image_rect(self) -> QRectF:
        if self.pixmap.isNull() or not self.record:
            return QRectF()
        return QRectF(self.viewport.offset_x, self.viewport.offset_y,
                      self.record.width * self.viewport.scale, self.record.height * self.viewport.scale)

    def _to_widget(self, box: tuple[float, float, float, float]) -> QRectF:
        if not self.record:
            return QRectF()
        x1, y1, x2, y2 = box
        left, top = self.viewport.image_to_view(x1, y1)
        right, bottom = self.viewport.image_to_view(x2, y2)
        return QRectF(left, top, right - left, bottom - top)

    def _to_image(self, point: QPointF) -> QPointF:
        if not self.record:
            return QPointF()
        x, y = self.viewport.view_to_image(point.x(), point.y())
        return QPointF(x, y)

    def _push_history(self, before: list[Detection]) -> bool:
        if not self.record or before == self._editable_detections():
            return False
        self._history.append(copy.deepcopy(before)); self._history = self._history[-50:]
        self._future.clear(); self._emit_state(); return True

    def _emit_state(self) -> None:
        self.canUndoChanged.emit(bool(self._history)); self.canRedoChanged.emit(bool(self._future))
        self.selectionChanged.emit(self.selected)
        box = None
        detections = self._editable_detections()
        if self.record and 0 <= self.selected < len(detections):
            box = normalize_int_box(detections[self.selected].box, self.record.width, self.record.height)
        self.selectedBoxChanged.emit(box)
        self.trackBoxDirtyChanged.emit(self.track_box_dirty)

    def add_detection(self, detection: Detection) -> None:
        if not self.record:
            return
        before = copy.deepcopy(self._editable_detections())
        detection = copy.deepcopy(detection)
        detection.x1, detection.y1, detection.x2, detection.y2 = normalize_int_box(detection.box, self.record.width, self.record.height)
        detection.manually_edited = True
        detections = self._editable_detections(); detections.append(detection)
        self._replace_editable_detections(detections); self.selected = len(detections) - 1
        self._push_history(before); self.changed.emit(); self._emit_state(); self.update()

    def apply_box_coordinates(self, x: int, y: int, width: int, height: int) -> None:
        detections = self._editable_detections()
        if not self.record or not (0 <= self.selected < len(detections)):
            return
        before = copy.deepcopy(detections)
        box = normalize_int_box((x, y, x + max(1, width), y + max(1, height)), self.record.width, self.record.height)
        detection = detections[self.selected]
        detection.x1, detection.y1, detection.x2, detection.y2 = box; detection.manually_edited = True
        if self._push_history(before): self.changed.emit()
        self._emit_state(); self.update()

    def fit_to_window(self) -> None:
        self._fit_mode = True; self._configure_viewport(True); self.zoomChanged.emit(self.viewport.scale); self.update()

    def set_zoom(self, scale: float, anchor: QPointF | None = None) -> None:
        self._fit_mode = False
        self.viewport.set_scale(scale, anchor.x() if anchor else None, anchor.y() if anchor else None)
        self.zoomChanged.emit(self.viewport.scale); self.update()

    def zoom_in(self) -> None: self.set_zoom(self.viewport.scale * 1.25)
    def zoom_out(self) -> None: self.set_zoom(self.viewport.scale / 1.25)

    def undo(self) -> None:
        if self.record and self._history:
            self._future.append(copy.deepcopy(self._editable_detections()))
            self._replace_editable_detections(self._history.pop())
            self.selected = -1
            self.changed.emit()
            self._emit_state()
            self.update()

    def redo(self) -> None:
        if self.record and self._future:
            self._history.append(copy.deepcopy(self._editable_detections()))
            self._replace_editable_detections(self._future.pop())
            self.selected = -1
            self.changed.emit()
            self._emit_state()
            self.update()

    def delete_selected(self) -> None:
        detections = self._editable_detections()
        if self.record and 0 <= self.selected < len(detections):
            before = copy.deepcopy(detections)
            detections.pop(self.selected); self._replace_editable_detections(detections)
            self.selected = -1
            self._push_history(before)
            self.changed.emit()
            self._emit_state()
            self.update()

    def set_selected_class(self, class_id: str) -> None:
        self.active_class_id = class_id
        detections = self._editable_detections()
        if self.record and 0 <= self.selected < len(detections) and class_id:
            if detections[self.selected].class_id == class_id:
                return
            before = copy.deepcopy(detections)
            detections[self.selected].class_id = class_id
            detections[self.selected].manually_edited = True
            self._push_history(before)
            self.changed.emit()
            self._emit_state()
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111827"))
        target = self._image_rect()
        if self.pixmap.isNull():
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "选择图片目录并扫描后开始审核")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.viewport.scale < 1.0)
        painter.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))
        if self._track_edit_mode and self._track_detection is None:
            message = "已标记：目标不可见" if self._track_state == "rejected" else "本帧未跟踪到目标，请在目标可见时补画矩形框"
            notice = QRectF(target.center().x() - 210, target.top() + 16, 420, 38)
            painter.fillRect(notice, QColor("#7c2d12dd")); painter.setPen(QColor("#fff7ed"))
            painter.drawText(notice, Qt.AlignmentFlag.AlignCenter, message)
        class_map = {item.class_id: (index, item.name) for index, item in enumerate(self.classes)}
        base_detections = self.record.detections if self.record else []
        if self._track_edit_mode:
            base_detections = [item for item in base_detections if not self._track_id or item.track_id != self._track_id]
        paint_items = [(item, False, -1) for item in base_detections]
        if self._track_edit_mode and self._track_detection is not None:
            paint_items.append((self._track_detection, True, 0))
        elif not self._track_edit_mode:
            paint_items = [(item, True, index) for index, item in enumerate(base_detections)]
        for detection, editable, edit_index in paint_items:
            class_index, name = class_map.get(detection.class_id, (0, "未知"))
            if self._track_edit_mode and editable:
                color = QColor("#22c55e") if self._track_state == "accepted" else QColor("#f59e0b")
            else:
                color = BOX_COLORS[class_index % len(BOX_COLORS)]
            is_selected = editable and edit_index == self.selected
            painter.setPen(QPen(QColor("#ffffff") if is_selected else color, 3 if is_selected else 2))
            rect = self._to_widget(detection.box)
            painter.drawRect(rect)
            painter.fillRect(QRectF(rect.left(), max(0, rect.top() - 22), min(180, rect.width()), 22), color)
            painter.setPen(QColor("#0f172a"))
            label = self._track_details if self._track_edit_mode and editable else f"{name} {detection.confidence:.2f}"
            painter.drawText(QRectF(rect.left() + 4, max(0, rect.top() - 22), 176, 22), Qt.AlignmentFlag.AlignVCenter, label)
            if is_selected:
                for hx, hy in handle_points((rect.left(), rect.top(), rect.right(), rect.bottom())).values():
                    painter.fillRect(QRectF(hx - 5, hy - 5, 10, 10), QColor("#ffffff"))
                    painter.setPen(QPen(color, 1)); painter.drawRect(QRectF(hx - 5, hy - 5, 10, 10))
        if self._cursor_image and self.underMouse():
            ix, iy = self._cursor_image; vx, vy = self.viewport.image_to_view(ix, iy)
            painter.setPen(QPen(QColor("#f8fafc80"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(vx, target.top()), QPointF(vx, target.bottom()))
            painter.drawLine(QPointF(target.left(), vy), QPointF(target.right(), vy))
            text = f"X {ix}  Y {iy}"
            detections = self._editable_detections()
            if self.record and 0 <= self.selected < len(detections):
                x1, y1, x2, y2 = normalize_int_box(detections[self.selected].box, self.record.width, self.record.height)
                text += f"   框 {x1},{y1}  {x2-x1}×{y2-y1}px"
            painter.setPen(QColor("#f8fafc")); painter.drawText(12, self.height() - 12, text)
        if self._mode == "draw" and self._start is not None and self._cursor_image is not None:
            preview = normalize_int_box((self._start.x(), self._start.y(), *self._cursor_image), self.record.width, self.record.height)
            painter.setPen(QPen(QColor("#f8fafc"), 2, Qt.PenStyle.DashLine)); painter.drawRect(self._to_widget(preview))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self.record:
            return
        point = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and self._space_down):
            self._mode = "pan"; self._pan_start = point; self._pan_origin = (self.viewport.offset_x, self.viewport.offset_y); return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        detections = self._editable_detections()
        for index in range(len(detections) - 1, -1, -1):
            rect = self._to_widget(detections[index].box)
            handle = hit_test_handle((rect.left(), rect.top(), rect.right(), rect.bottom()), point.x(), point.y())
            if handle:
                self.selected = index; self._mode = "resize"; self._active_handle = handle; break
            if rect.contains(point):
                self.selected = index; self._mode = "move"; break
        else:
            if not self.active_class_id or not self._image_rect().contains(point):
                self.selected = -1; self._emit_state(); self.update()
                return
            self.selected = -1; self._mode = "draw"
        self._start = self._to_image(point)
        self._origin_box = detections[self.selected].box if self.selected >= 0 else None
        self._action_snapshot = copy.deepcopy(detections)
        self._emit_state()
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self.record:
            return
        image_point = self._to_image(event.position())
        self._cursor_image = (int(round(image_point.x())), int(round(image_point.y())))
        if self._mode == "pan" and self._pan_start:
            self.viewport.offset_x = self._pan_origin[0] + event.position().x() - self._pan_start.x()
            self.viewport.offset_y = self._pan_origin[1] + event.position().y() - self._pan_start.y()
            self.viewport.clamp_pan(); self.update(); return
        if self._start is None:
            self.update(); return
        current = self._to_image(event.position())
        detections = self._editable_detections()
        if self._mode == "move" and self.selected >= 0 and self._origin_box:
            dx, dy = current.x() - self._start.x(), current.y() - self._start.y()
            box = move_int_box(self._origin_box, dx, dy, self.record.width, self.record.height)
            detection = detections[self.selected]
            detection.x1, detection.y1, detection.x2, detection.y2 = box
            detection.manually_edited = True
        elif self._mode == "resize" and self.selected >= 0 and self._origin_box and self._active_handle:
            box, self._active_handle = resize_int_box(detections[self.selected].box, self._active_handle, current.x(), current.y(), self.record.width, self.record.height)
            detection = detections[self.selected]
            detection.x1, detection.y1, detection.x2, detection.y2 = box
            detection.manually_edited = True
        self._emit_state()
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._mode == "pan":
            self._mode = ""; self._pan_start = None; return
        if not self.record or self._start is None:
            return
        current = self._to_image(event.position())
        if self._mode == "draw":
            x1, y1, x2, y2 = normalize_int_box((self._start.x(), self._start.y(), current.x(), current.y()), self.record.width, self.record.height)
            if x2 > x1 and y2 > y1:
                detections = self._editable_detections()
                detections.append(Detection(self.active_class_id, x1, y1, x2, y2, 1.0, source="manual", manually_edited=True, track_id=self._track_id))
                self._replace_editable_detections(detections); self.selected = len(detections) - 1
        changed = self._push_history(self._action_snapshot or [])
        self._start = None; self._origin_box = None; self._mode = ""
        self._active_handle = None; self._action_snapshot = None
        if changed: self.changed.emit()
        self._emit_state(); self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.25 if event.angleDelta().y() > 0 else 0.8
            self.set_zoom(self.viewport.scale * factor, event.position()); event.accept(); return
        self.viewport.pan(-event.angleDelta().x(), event.angleDelta().y()); self._fit_mode = False; self.update(); event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event); self._configure_viewport(self._fit_mode); self.zoomChanged.emit(self.viewport.scale)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self._space_down = True; event.accept(); return
        if event.key() == Qt.Key.Key_Escape:
            if self.record and self._action_snapshot is not None:
                self._replace_editable_detections(self._action_snapshot)
            self._start = None; self._origin_box = None; self._action_snapshot = None; self._active_handle = None; self._mode = ""
            self._emit_state(); self.update(); event.accept(); return
        directions = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        detections = self._editable_detections()
        if event.key() in directions and self.record and 0 <= self.selected < len(detections):
            step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            dx, dy = directions[event.key()]; before = copy.deepcopy(detections)
            detection = detections[self.selected]
            detection.x1, detection.y1, detection.x2, detection.y2 = move_int_box(detection.box, dx * step, dy * step, self.record.width, self.record.height)
            detection.manually_edited = True
            if self._push_history(before): self.changed.emit()
            self._emit_state(); self.update(); event.accept(); return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self._space_down = False; event.accept(); return
        super().keyReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        if self.record:
            point = event.pos()
            detections = self._editable_detections()
            for index in range(len(detections) - 1, -1, -1):
                if self._to_widget(detections[index].box).adjusted(-6, -6, 6, 6).contains(point):
                    self.selected = index; self._emit_state(); self.update(); break
        menu = QMenu(self)
        undo_action = menu.addAction("撤销\tCtrl+Z", self.undo); undo_action.setEnabled(bool(self._history))
        redo_action = menu.addAction("重做\tCtrl+Y", self.redo); redo_action.setEnabled(bool(self._future))
        menu.addSeparator(); delete_action = menu.addAction("删除选中框\tDelete", self.delete_selected)
        delete_action.setEnabled(bool(self.record and 0 <= self.selected < len(self._editable_detections())))
        menu.exec(event.globalPos())


class AnnotationPage(QWidget):
    datasetReady = Signal(str)
    trainRequested = Signal(str)
    log = Signal(str)
    incrementalMergeRequested = Signal(str, str, str)
    guideRequested = Signal(str)
    capabilitiesChanged = Signal(object)

    def __init__(self, settings: AppSettings, settings_path: Path, history_registry=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.settings_path = settings_path
        layout = ProjectStorageLayout.current()
        self.storage_policy = StoragePolicy((layout.root, layout.project_root))
        self.history_registry = history_registry
        self.project: AnnotationProject | None = None
        self.project_path: Path | None = None
        self.service: AnnotationService | None = None
        self.track_service: TrackService | None = None
        self.backfill_service: YoloBackfillService | None = None
        self.translation_backend = LocalCTranslate2Backend(
            Path(settings.annotation_cache_dir) / "translation" / "zh_en_1_9"
        )
        self.prompt_translator = HybridPromptTranslator(self.translation_backend)
        self.workflow_controller = AnnotationWorkflowController()
        self._loading_class_table = False
        self._translation_cancelled = False
        self.task_thread: QThread | None = None
        self.task_worker: TaskWorker | None = None
        self.export_thread: QThread | None = None
        self.export_worker: ExportWorker | None = None
        self.export_service: DatasetExportService | None = None
        self.export_train_after = False
        self.last_export_result: ExportResult | None = None
        self.dependency_process: QProcess | None = None
        self.capability_thread: QThread | None = None
        self.capability_worker: CapabilityProbeWorker | None = None
        self.capability_snapshot: AnnotationCapabilitySnapshot | None = None
        self.capability_token: CapabilityCancellationToken | None = None
        self.current_task_name = "任务"
        self.credential_store = CredentialStore()
        self._build_ui()
        # Let construction and short-lived UI tests finish before spawning the external Python probe.
        self.capability_probe_timer = QTimer(self)
        self.capability_probe_timer.setSingleShot(True)
        self.capability_probe_timer.timeout.connect(self._refresh_capabilities)
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            self.capability_probe_timer.start(300)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.capability_probe_timer.stop()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self); root.setContentsMargins(24, 10, 24, 10); root.setSpacing(8)
        title = QLabel("数据集自动标注"); title.setObjectName("PageTitle")
        subtitle = QLabel("文本开放词汇检测 · 示例图筛选 · 视觉 API 风险复核 · YOLO 数据集导出")
        subtitle.setObjectName("PageSubtitle")
        root.addWidget(title); root.addWidget(subtitle)
        root.addWidget(self._build_capability_panel())
        self.next_action_banner = NextActionBanner()
        self.next_action_banner.set_action("选择图片目录", "先扫描图片并确认中文类别。", "定位当前操作", "annotation_basics")
        self.next_action_banner.actionRequested.connect(self._focus_next_action)
        self.next_action_banner.learnMoreRequested.connect(self.guideRequested)
        root.addWidget(self.next_action_banner)
        self.tabs = QTabWidget(); self.tabs.setObjectName("AnnotationTabs")
        self.tabs.addTab(self._build_setup_tab(), "1  数据与类别")
        self.tabs.addTab(self._build_review_tab(), "2  自动标注与审核")
        self.tabs.addTab(self._build_export_tab(), "3  导出与训练")
        self.tabs.currentChanged.connect(lambda index: self._refresh_export_summary() if index == 2 else None)
        root.addWidget(self.tabs, 1)

    def _build_capability_panel(self) -> QWidget:
        panel = QFrame(); panel.setObjectName("annotation_capability_panel"); panel.setProperty("guideAnchor", "annotation_capability_panel")
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        panel.setMaximumHeight(58)
        layout = QVBoxLayout(panel); layout.setContentsMargins(12, 8, 12, 8); layout.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("自动标注能力")
        title.setObjectName("SectionTitle")
        self.capability_python_label = QLabel("正在检查训练/SAM2 Python...")
        self.capability_python_label.setObjectName("HintText")
        self.capability_overview_label = QLabel("Grounding DINO / SAM2 / CLIP / 本地翻译：正在检查")
        self.capability_overview_label.setObjectName("HintText")
        self.capability_refresh_btn = QPushButton("快速重新检测")
        self.capability_refresh_btn.clicked.connect(self._refresh_capabilities)
        self.capability_verify_btn = QPushButton("深度验证全部")
        self.capability_verify_btn.clicked.connect(lambda: self._verify_capabilities())
        self.capability_prepare_btn = QPushButton("准备缺失模型")
        self.capability_prepare_btn.clicked.connect(self._prepare_missing_models)
        self.capability_details_btn = QPushButton("展开详情")
        self.capability_details_btn.setCheckable(True)
        header.addWidget(title); header.addWidget(self.capability_python_label, 1)
        for button in (self.capability_refresh_btn, self.capability_verify_btn, self.capability_prepare_btn, self.capability_details_btn): header.addWidget(button)
        layout.addLayout(header); layout.addWidget(self.capability_overview_label)
        self.capability_details = QFrame(); details_layout = QGridLayout(self.capability_details)
        details_layout.setContentsMargins(0, 3, 0, 0); details_layout.setSpacing(6)
        self.capability_details_btn.toggled.connect(self.capability_details.setVisible)
        self.capability_details_btn.toggled.connect(lambda shown: self.capability_details_btn.setText("收起详情" if shown else "展开详情"))
        self.capability_details_btn.toggled.connect(
            lambda shown: panel.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Preferred if shown else QSizePolicy.Policy.Ignored,
            )
        )
        self.capability_details_btn.toggled.connect(lambda shown: panel.setMaximumHeight(16777215 if shown else 58))
        self.capability_rows: dict[CapabilityId, tuple[QLabel, QLabel, QPushButton]] = {}
        for row, capability in enumerate(("grounding_dino", "sam2", "clip", "translation", "vision_api"), start=1):
            name = QLabel(capability)
            status = QLabel("尚未检测"); status.setWordWrap(True); status.setObjectName("HintText")
            verify = QPushButton("验证")
            verify.clicked.connect(lambda _checked=False, item=capability: self._verify_capabilities((item,)))
            if capability == "vision_api": verify.setVisible(False)
            details_layout.addWidget(name, row, 0); details_layout.addWidget(status, row, 1); details_layout.addWidget(verify, row, 2)
            self.capability_rows[capability] = (name, status, verify)
        details_layout.setColumnStretch(1, 1)
        self.capability_details.setVisible(False); layout.addWidget(self.capability_details)
        return panel

    @staticmethod
    def _row(edit: QLineEdit, button: QPushButton) -> QWidget:
        widget = QWidget(); layout = QHBoxLayout(widget); layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1); layout.addWidget(button); return widget

    def _build_setup_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page); layout.setSpacing(12)
        paths = QFrame(); paths.setObjectName("DataCard"); form = QFormLayout(paths)
        self.source_edit = QLineEdit(); self.source_edit.setObjectName("annotation_source"); self.source_edit.setProperty("guideAnchor", "annotation_source"); self.source_edit.setAccessibleName("源图片目录")
        source_btn = QPushButton("选择目录"); source_btn.clicked.connect(self._browse_source)
        self.output_edit = QLineEdit(str(Path(self.settings.output_dir) / "datasets")); self.output_edit.setAccessibleName("数据集输出目录")
        output_btn = QPushButton("选择目录"); output_btn.clicked.connect(self._browse_output)
        form.addRow("源图片目录", self._row(self.source_edit, source_btn)); form.addRow("输出根目录", self._row(self.output_edit, output_btn))
        layout.addWidget(paths)
        toolbar = QHBoxLayout()
        self.scan_btn = QPushButton("扫描图片"); self.scan_btn.setObjectName("PrimaryButton"); self.scan_btn.clicked.connect(self._scan_images)
        load_btn = QPushButton("打开已有项目"); load_btn.clicked.connect(self._load_project)
        self.append_source_btn = QPushButton("添加图片文件夹"); self.append_source_btn.clicked.connect(self._append_source_directory); self.append_source_btn.setEnabled(False)
        self.scan_summary = QLabel("先选择图片目录，再扫描并自动分组")
        toolbar.addWidget(self.scan_btn); toolbar.addWidget(load_btn); toolbar.addWidget(self.append_source_btn); toolbar.addWidget(self.scan_summary, 1); layout.addLayout(toolbar)

        self.class_section = QFrame(); self.class_section.setObjectName("DataCard")
        class_layout = QVBoxLayout(self.class_section); class_layout.setSpacing(10)
        class_title = QLabel("告诉应用要找什么"); class_title.setObjectName("SectionTitle")
        class_help = QLabel("只需输入中文。外观描述越具体，小目标候选越准确，例如“粉蓝色小玩具球”。")
        class_help.setWordWrap(True); class_help.setObjectName("PageSubtitle")
        class_layout.addWidget(class_title); class_layout.addWidget(class_help)
        self.class_table = QTableWidget(0, 6)
        self.class_table.setHorizontalHeaderLabels(["对象名称（中文）", "外观描述（中文，可选）", "翻译状态", "英文检测提示（高级）", "示例裁剪图（高级）", "相似度（高级）"])
        self.class_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.class_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.class_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.class_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.class_table.itemChanged.connect(self._class_item_changed)
        for column in (3, 4, 5): self.class_table.setColumnHidden(column, True)
        class_layout.addWidget(self.class_table, 1)
        actions = QGridLayout(); actions.setHorizontalSpacing(8); actions.setVerticalSpacing(8)
        add_btn = QPushButton("添加对象"); add_btn.clicked.connect(lambda: self._add_class_row())
        remove_btn = QPushButton("删除对象"); remove_btn.clicked.connect(self._remove_class_row)
        self.translation_install_btn = QPushButton("安装本地中文翻译组件（约 75MB）"); self.translation_install_btn.clicked.connect(self._install_translation_model); self.translation_install_btn.setVisible(False)
        self.translation_cancel_btn = QPushButton("取消翻译下载"); self.translation_cancel_btn.clicked.connect(self._cancel_task); self.translation_cancel_btn.setVisible(False)
        self.translation_progress = QProgressBar(); self.translation_progress.setVisible(False)
        self.confirm_btn = QPushButton("确认对象并继续"); self.confirm_btn.setObjectName("PrimaryButton"); self.confirm_btn.clicked.connect(self._confirm_classes)
        self.advanced_toggle = QPushButton("显示高级设置"); self.advanced_toggle.setCheckable(True); self.advanced_toggle.toggled.connect(self._toggle_setup_advanced)
        actions.addWidget(add_btn, 0, 0); actions.addWidget(remove_btn, 0, 1); actions.addWidget(self.translation_install_btn, 0, 2); actions.addWidget(self.translation_cancel_btn, 0, 3)
        actions.addWidget(self.advanced_toggle, 1, 0); actions.addWidget(self.confirm_btn, 1, 2)
        actions.setColumnStretch(2, 1); class_layout.addLayout(actions); class_layout.addWidget(self.translation_progress)

        self.setup_advanced_panel = QFrame(); self.setup_advanced_panel.setObjectName("HelpCard"); advanced_layout = QVBoxLayout(self.setup_advanced_panel)
        advanced_actions = QHBoxLayout()
        reference_btn = QPushButton("添加示例裁剪图"); reference_btn.clicked.connect(self._add_reference_images)
        restore_prompt_btn = QPushButton("恢复自动翻译"); restore_prompt_btn.clicked.connect(self._restore_auto_prompt)
        offline_translation_btn = QPushButton("导入离线翻译包"); offline_translation_btn.clicked.connect(self._import_translation_package)
        self.suggest_btn = QPushButton("视觉 API 建议类别"); self.suggest_btn.clicked.connect(self._suggest_classes)
        for button in (reference_btn, restore_prompt_btn, offline_translation_btn, self.suggest_btn): advanced_actions.addWidget(button)
        advanced_actions.addStretch(1); advanced_layout.addLayout(advanced_actions)
        self.api_enabled = QCheckBox("启用视觉 API（默认关闭，每次上传前确认）"); self.api_enabled.setChecked(self.settings.vision_api_enabled)
        self.api_base_edit = QLineEdit(self.settings.vision_api_base_url); self.api_model_edit = QLineEdit(self.settings.vision_api_model)
        api_form = QFormLayout(); api_form.addRow(self.api_enabled); api_form.addRow("OpenAI-compatible Base URL", self.api_base_edit); api_form.addRow("视觉模型", self.api_model_edit)
        key_btn = QPushButton("设置 API 密钥（Windows 凭据）"); key_btn.clicked.connect(self._set_api_key); api_form.addRow("密钥", key_btn)
        api_box = QFrame(); api_box.setObjectName("HelpCard"); api_box.setLayout(api_form); advanced_layout.addWidget(api_box)
        advanced = QFrame(); advanced.setObjectName("HelpCard"); advanced_form = QFormLayout(advanced)
        self.cache_edit = QLineEdit(self.settings.annotation_cache_dir); cache_btn = QPushButton("选择缓存目录"); cache_btn.clicked.connect(self._browse_cache)
        self.hf_endpoint_edit = QLineEdit(self.settings.annotation_hf_endpoint)
        self.grounding_model_edit = QLineEdit(self.settings.annotation_grounding_model)
        self.clip_model_edit = QLineEdit(self.settings.annotation_clip_model)
        self.box_threshold_spin = self._threshold_spin(self.settings.annotation_box_threshold)
        self.text_threshold_spin = self._threshold_spin(self.settings.annotation_text_threshold)
        self.nms_threshold_spin = self._threshold_spin(self.settings.annotation_nms_iou)
        self.similarity_threshold_spin = self._threshold_spin(self.settings.annotation_similarity_threshold)
        advanced_form.addRow("模型缓存", self._row(self.cache_edit, cache_btn))
        advanced_form.addRow("Hugging Face Endpoint", self.hf_endpoint_edit)
        advanced_form.addRow("Grounding DINO 模型", self.grounding_model_edit)
        advanced_form.addRow("CLIP 模型", self.clip_model_edit)
        self.sam2_model_edit = QLineEdit(self.settings.annotation_sam2_model)
        advanced_form.addRow("SAM2 视频模型", self.sam2_model_edit)
        thresholds = QWidget(); threshold_layout = QHBoxLayout(thresholds); threshold_layout.setContentsMargins(0, 0, 0, 0)
        for label, spin in (("框", self.box_threshold_spin), ("文本", self.text_threshold_spin), ("NMS", self.nms_threshold_spin), ("示例", self.similarity_threshold_spin)):
            threshold_layout.addWidget(QLabel(label)); threshold_layout.addWidget(spin)
        advanced_form.addRow("高级阈值", thresholds)
        advanced_layout.addWidget(advanced); self.setup_advanced_panel.setVisible(False); class_layout.addWidget(self.setup_advanced_panel)
        self.class_section.setVisible(False); layout.addWidget(self.class_section, 1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QFrame.Shape.NoFrame); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); scroll.setWidget(page)
        return scroll

    @staticmethod
    def _threshold_spin(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(); spin.setRange(0.0, 1.0); spin.setSingleStep(0.05); spin.setDecimals(2); spin.setValue(value); return spin

    def _build_review_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page); layout.setSpacing(10)
        workflow = QFrame(); workflow.setObjectName("DataCard"); workflow_layout = QGridLayout(workflow); workflow_layout.setHorizontalSpacing(10); workflow_layout.setVerticalSpacing(8)
        self.workflow_steps_label = QLabel("  →  ".join(self.workflow_controller.STEPS)); self.workflow_steps_label.setObjectName("PageSubtitle")
        self.workflow_title = QLabel("选择一张清晰帧"); self.workflow_title.setObjectName("SectionTitle")
        self.workflow_instruction = QLabel("先选择序列，再从左侧选择目标最清晰的图片。"); self.workflow_instruction.setWordWrap(True)
        self.sequence_combo = QComboBox(); self.sequence_combo.setObjectName("annotation_sequence"); self.sequence_combo.setProperty("guideAnchor", "annotation_sequence"); self.sequence_combo.setMinimumWidth(220); self.sequence_combo.currentIndexChanged.connect(self._sequence_changed)
        self.workflow_primary_btn = QPushButton("请选择图片"); self.workflow_primary_btn.setObjectName("PrimaryButton"); self.workflow_primary_btn.clicked.connect(self._workflow_primary_action)
        self.annotate_btn = self.workflow_primary_btn
        self.candidate_action_btn = QPushButton("帮我找候选"); self.candidate_action_btn.clicked.connect(self._candidate_action); self.candidate_action_btn.setVisible(False)
        self.more_actions_btn = QPushButton("更多操作"); self.more_actions_btn.setCheckable(True); self.more_actions_btn.toggled.connect(lambda checked: self.review_advanced_panel.setVisible(checked))
        self.cancel_btn = QPushButton("取消当前任务"); self.cancel_btn.setEnabled(False); self.cancel_btn.setVisible(False); self.cancel_btn.clicked.connect(self._cancel_task)
        workflow_layout.addWidget(self.workflow_steps_label, 0, 0, 1, 4)
        workflow_layout.addWidget(self.workflow_title, 1, 0); workflow_layout.addWidget(self.workflow_instruction, 1, 1, 1, 3)
        workflow_layout.addWidget(QLabel("当前序列"), 2, 0); workflow_layout.addWidget(self.sequence_combo, 2, 1)
        workflow_layout.addWidget(self.workflow_primary_btn, 2, 2); workflow_layout.addWidget(self.candidate_action_btn, 2, 3)
        workflow_layout.addWidget(self.more_actions_btn, 3, 0); workflow_layout.addWidget(self.cancel_btn, 3, 3)
        layout.addWidget(workflow)

        self.annotation_status = QLabel("准备就绪"); self.annotation_progress = QProgressBar(); self.annotation_progress.setRange(0, 100); self.annotation_progress.setValue(0); self.annotation_progress.setVisible(False)
        status_row = QHBoxLayout(); status_row.addWidget(self.annotation_status, 1); status_row.addWidget(self.annotation_progress); layout.addLayout(status_row)

        self.review_advanced_panel = QFrame(); self.review_advanced_panel.setObjectName("HelpCard"); advanced_grid = QGridLayout(self.review_advanced_panel)
        self.track_combo = QComboBox(); self.track_combo.currentIndexChanged.connect(self._track_changed)
        dep_btn = QPushButton("检查依赖"); dep_btn.clicked.connect(self._check_dependencies)
        install_btn = QPushButton("安装依赖"); install_btn.clicked.connect(self._install_dependencies)
        model_btn = QPushButton("准备模型"); model_btn.clicked.connect(self._prepare_models)
        correction_btn = QPushButton("当前框作为修正种子"); correction_btn.clicked.connect(self._set_track_seed)
        rerun_btn = QPushButton("局部重新跟踪"); rerun_btn.clicked.connect(self._propagate_track)
        reject_track_btn = QPushButton("拒绝整条轨迹"); reject_track_btn.clicked.connect(self._reject_track)
        negative_btn = QPushButton("标记为真实负样本"); negative_btn.clicked.connect(self._mark_true_negative)
        self.api_review_btn = QPushButton("可选：视觉 API 复核"); self.api_review_btn.clicked.connect(self._review_risks)
        advanced_grid.addWidget(QLabel("轨迹"), 0, 0); advanced_grid.addWidget(self.track_combo, 0, 1, 1, 3)
        for index, button in enumerate((correction_btn, rerun_btn, negative_btn, dep_btn, install_btn, model_btn, self.api_review_btn, reject_track_btn)):
            advanced_grid.addWidget(button, 1 + index // 4, index % 4)
        self.review_advanced_panel.setVisible(False); layout.addWidget(self.review_advanced_panel)

        self.frame_review_widget = QFrame(); self.frame_review_widget.setObjectName("annotation_review_actions"); self.frame_review_widget.setProperty("guideAnchor", "annotation_review_actions")
        frame_actions = QHBoxLayout(self.frame_review_widget); frame_actions.setContentsMargins(10, 8, 10, 8)
        self.frame_review_summary = QLabel("逐帧审核")
        self.confirm_frame_btn = QPushButton("本帧正确"); self.confirm_frame_btn.clicked.connect(self._confirm_current_frame)
        self.correct_frame_btn = QPushButton("修正本帧并自动重跟踪"); self.correct_frame_btn.clicked.connect(self._correct_current_frame)
        self.invisible_frame_btn = QPushButton("目标不可见"); self.invisible_frame_btn.clicked.connect(self._reject_current_frame)
        frame_actions.addWidget(self.frame_review_summary, 1); frame_actions.addWidget(self.confirm_frame_btn); frame_actions.addWidget(self.correct_frame_btn); frame_actions.addWidget(self.invisible_frame_btn)
        self.frame_review_widget.setVisible(False); layout.addWidget(self.frame_review_widget)

        splitter = QSplitter(); self.image_list = QListWidget(); self.image_list.setMinimumWidth(230); self.image_list.setIconSize(QSize(80, 56)); self.image_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.image_list.currentRowChanged.connect(self._show_image)
        splitter.addWidget(self.image_list)
        center = QWidget(); center_layout = QVBoxLayout(center); center_layout.setContentsMargins(8, 0, 8, 0)
        self.canvas = AnnotationCanvas(); self.canvas.setObjectName("annotation_canvas"); self.canvas.setProperty("guideAnchor", "annotation_canvas")
        self.edit_toolbar_widget = QFrame(); edit_controls = QVBoxLayout(self.edit_toolbar_widget); edit_controls.setContentsMargins(0, 0, 0, 0); edit_controls.setSpacing(5)
        edit_primary = QGridLayout(); edit_primary.setHorizontalSpacing(6); edit_primary.setVerticalSpacing(5)
        edit_precision = QHBoxLayout(); edit_precision.setSpacing(5)
        self.filter_combo = QComboBox(); self.filter_combo.addItems(["当前序列", "轨迹关键帧", "轨迹异常", "全部", "未审核", "候选种子", "低置信度", "无目标", "API 风险", "失败"]); self.filter_combo.currentTextChanged.connect(self._refresh_image_list)
        self.class_combo = QComboBox(); self.class_combo.currentIndexChanged.connect(self._canvas_class_changed)
        self.delete_box_btn = QPushButton("删除选中框"); self.delete_box_btn.clicked.connect(self.canvas.delete_selected); self.delete_box_btn.setEnabled(False)
        self.undo_btn = QPushButton("撤销"); self.undo_btn.clicked.connect(self.canvas.undo); self.undo_btn.setEnabled(False)
        self.redo_btn = QPushButton("重做"); self.redo_btn.clicked.connect(self.canvas.redo); self.redo_btn.setEnabled(False)
        self.x_spin = QSpinBox(); self.y_spin = QSpinBox(); self.w_spin = QSpinBox(); self.h_spin = QSpinBox()
        for spin in (self.x_spin, self.y_spin, self.w_spin, self.h_spin): spin.setRange(0, 99999); spin.setFixedWidth(74); spin.setEnabled(False)
        self.w_spin.setMinimum(1); self.h_spin.setMinimum(1)
        self.apply_coordinates_btn = QPushButton("应用坐标"); self.apply_coordinates_btn.clicked.connect(self._apply_canvas_coordinates); self.apply_coordinates_btn.setEnabled(False)
        self.zoom_out_btn = QPushButton("−"); self.zoom_out_btn.setToolTip("缩小"); self.zoom_out_btn.clicked.connect(self.canvas.zoom_out)
        self.zoom_in_btn = QPushButton("+"); self.zoom_in_btn.setToolTip("放大"); self.zoom_in_btn.clicked.connect(self.canvas.zoom_in)
        self.fit_btn = QPushButton("适应窗口"); self.fit_btn.clicked.connect(self.canvas.fit_to_window)
        self.actual_size_btn = QPushButton("100%"); self.actual_size_btn.clicked.connect(lambda: self.canvas.set_zoom(1.0))
        self.zoom_label = QLabel("100%")
        self.details_btn = QPushButton("详细信息"); self.details_btn.setCheckable(True); self.details_btn.toggled.connect(lambda checked: self.details_panel.setVisible(checked))
        edit_primary.addWidget(QLabel("绘制类别"), 0, 0); edit_primary.addWidget(self.class_combo, 0, 1)
        edit_primary.addWidget(self.undo_btn, 0, 2); edit_primary.addWidget(self.redo_btn, 0, 3); edit_primary.addWidget(self.delete_box_btn, 0, 4)
        edit_primary.addWidget(QLabel("缩放"), 1, 0); edit_primary.addWidget(self.zoom_out_btn, 1, 1); edit_primary.addWidget(self.zoom_in_btn, 1, 2)
        edit_primary.addWidget(self.fit_btn, 1, 3); edit_primary.addWidget(self.actual_size_btn, 1, 4); edit_primary.addWidget(self.zoom_label, 1, 5); edit_primary.addWidget(self.details_btn, 1, 6)
        edit_primary.setColumnStretch(1, 1)
        for label, spin in (("X", self.x_spin), ("Y", self.y_spin), ("宽", self.w_spin), ("高", self.h_spin)):
            edit_precision.addWidget(QLabel(label)); edit_precision.addWidget(spin)
        edit_precision.addWidget(self.apply_coordinates_btn); edit_precision.addStretch(1)
        edit_controls.addLayout(edit_primary); edit_controls.addLayout(edit_precision)
        center_layout.addWidget(self.edit_toolbar_widget)
        self.review_filter_widget = QWidget(); controls = QHBoxLayout(self.review_filter_widget); controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("审核筛选")); controls.addWidget(self.filter_combo); controls.addStretch(1)
        center_layout.addWidget(self.review_filter_widget)
        hint = QLabel("拖动画框；Ctrl+滚轮缩放；中键或空格+拖动平移；方向键微调 1px，Shift 为 10px；Esc 取消当前操作")
        hint.setObjectName("PageSubtitle"); hint.setWordWrap(True); center_layout.addWidget(hint)
        self.canvas.changed.connect(self._canvas_changed)
        self.canvas.canUndoChanged.connect(self.undo_btn.setEnabled); self.canvas.canRedoChanged.connect(self.redo_btn.setEnabled)
        self.canvas.selectionChanged.connect(lambda index: self.delete_box_btn.setEnabled(index >= 0))
        self.canvas.selectedBoxChanged.connect(self._canvas_selection_box_changed)
        self.canvas.trackBoxDirtyChanged.connect(lambda _dirty: self._refresh_frame_review_actions())
        self.canvas.zoomChanged.connect(lambda scale: self.zoom_label.setText(f"{scale * 100:.0f}%"))
        center_layout.addWidget(self.canvas, 1)
        splitter.addWidget(center)
        self.details_panel = QFrame(); details_layout = QVBoxLayout(self.details_panel); details_layout.addWidget(QLabel("详细信息"))
        self.findings_text = QPlainTextEdit(); self.findings_text.setReadOnly(True); self.findings_text.setMinimumWidth(250); self.findings_text.setPlaceholderText("路径、内部状态和质量标记")
        details_layout.addWidget(self.findings_text); self.details_panel.setVisible(False)
        splitter.addWidget(self.details_panel); splitter.setStretchFactor(1, 1); layout.addWidget(splitter, 1)
        self._refresh_workflow()
        return page

    def _build_export_tab(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page); layout.setSpacing(14)
        self.export_summary = QLabel("完成审核后，这里会显示实际导出数量和安全排除数量。")
        self.export_summary.setWordWrap(True); self.export_summary.setObjectName("WorkspacePreview"); layout.addWidget(self.export_summary)
        options = QHBoxLayout()
        self.offline_aug_check = QCheckBox("生成固定离线增强图（高级，默认关闭）")
        self.offline_aug_check.setChecked(bool(self.settings.offline_augmentation_default))
        self.offline_aug_check.toggled.connect(self._refresh_export_summary)
        self.cleanup_exports_btn = QPushButton("清理未完成导出")
        self.cleanup_exports_btn.clicked.connect(self._cleanup_incomplete_exports)
        options.addWidget(self.offline_aug_check); options.addStretch(1); options.addWidget(self.cleanup_exports_btn); layout.addLayout(options)
        actions = QHBoxLayout()
        self.export_btn = QPushButton("生成 YOLO 数据集"); self.export_btn.setObjectName("annotation_export"); self.export_btn.setProperty("guideAnchor", "annotation_export"); self.export_btn.clicked.connect(lambda: self._export_dataset(False))
        self.export_train_btn = QPushButton("生成并转到训练"); self.export_train_btn.clicked.connect(lambda: self._export_dataset(True))
        backfill_btn = QPushButton("使用 best.pt 回标断裂帧"); backfill_btn.clicked.connect(self._backfill_with_yolo)
        actions.addWidget(self.export_btn); actions.addWidget(self.export_train_btn); actions.addWidget(backfill_btn); actions.addStretch(1); layout.addLayout(actions)
        self.export_progress = QProgressBar(); self.export_progress.setVisible(False); layout.addWidget(self.export_progress)
        progress_row = QHBoxLayout()
        self.export_progress_label = QLabel(""); self.export_file_label = QLabel(""); self.export_count_label = QLabel("")
        self.export_cancel_btn = QPushButton("取消导出"); self.export_cancel_btn.setProperty("tone", "danger"); self.export_cancel_btn.setVisible(False); self.export_cancel_btn.clicked.connect(self._cancel_export)
        progress_row.addWidget(self.export_progress_label); progress_row.addWidget(self.export_file_label, 1); progress_row.addWidget(self.export_count_label); progress_row.addWidget(self.export_cancel_btn)
        layout.addLayout(progress_row)
        result_actions = QHBoxLayout()
        self.open_export_btn = QPushButton("打开目录"); self.open_export_btn.setVisible(False); self.open_export_btn.clicked.connect(self._open_export_directory)
        self.open_report_btn = QPushButton("查看报告"); self.open_report_btn.setVisible(False); self.open_report_btn.clicked.connect(self._open_export_report)
        result_actions.addWidget(self.open_export_btn); result_actions.addWidget(self.open_report_btn); result_actions.addStretch(1); layout.addLayout(result_actions)
        self.export_result = QPlainTextEdit(); self.export_result.setReadOnly(True); self.export_result.setPlaceholderText("导出目录、data.yaml 和统计报告将在这里显示"); layout.addWidget(self.export_result, 1)
        self._refresh_incomplete_export_button()
        return page

    def _browse_source(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择源图片目录", self.source_edit.text())
        if path: self.source_edit.setText(path)

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择数据集输出目录", self.output_edit.text())
        if path: self.output_edit.setText(path)

    def _browse_cache(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择模型缓存目录", self.cache_edit.text())
        if path: self.cache_edit.setText(path)

    def _project_file(self) -> Path:
        source = Path(self.source_edit.text().strip())
        output = Path(self.output_edit.text().strip())
        safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in source.name) or "dataset"
        return output / f".{safe_name}_annotation_project.json"

    def _ensure_project(self) -> AnnotationProject:
        source, output = self.source_edit.text().strip(), self.output_edit.text().strip()
        if not source or not output: raise ValueError("请选择源图片目录和输出根目录")
        output = str(self.storage_policy.assert_write_path(output, "数据集输出目录"))
        self.output_edit.setText(output)
        created = self.project is None or Path(self.project.source_dir) != Path(source)
        if created:
            self.project = AnnotationProject(source, output, Path(source).name or "dataset")
        self.project.output_root = output
        self.project.settings["sequence_tracking_enabled"] = True
        self.project.settings["specialized_augmentation"] = True
        self.project.settings["sequence_gap_seconds"] = self.settings.annotation_sequence_gap_seconds
        if created or self.project_path is None:
            self.project_path = self._project_file()
        return self.project

    def _scan_images(self) -> None:
        try:
            project = self._ensure_project(); service = AnnotationService(GroundingDinoBackend())
            service.scan(project); project.save(self.project_path); self.scan_summary.setText(self._scan_summary_text("已扫描"))
            self.append_source_btn.setEnabled(True)
            self.class_section.setVisible(True)
            if self.class_table.rowCount() == 0: self._add_class_row()
            self._refresh_sequences(); self._activate_current_sequence(reset_filter=True)
        except Exception as exc: QMessageBox.warning(self, "扫描失败", str(exc))

    def _load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开标注项目", self.source_edit.text(), "JSON (*.json)")
        if not path: return
        try:
            self.project = AnnotationProject.load(Path(path)); self.project_path = Path(path); self.source_edit.setText(self.project.source_dir); self.output_edit.setText(self.project.output_root); self._load_classes(); self.class_section.setVisible(True); self.scan_summary.setText(self._scan_summary_text("已恢复")); self._refresh_sequences(); self._activate_current_sequence(reset_filter=True)
            self.append_source_btn.setEnabled(True)
        except Exception as exc: QMessageBox.warning(self, "打开失败", str(exc))

    def start_dataset_expansion(self, record) -> None:
        snapshot = Path(record.output_dir) / "annotation_project.json"
        if not snapshot.is_file():
            raise FileNotFoundError(f"基础数据集缺少 annotation_project.json：{snapshot}")
        base = AnnotationProject.load(snapshot)
        project = copy.deepcopy(base)
        project.parent_project_id = base.project_id
        project.project_id = uuid4().hex
        project.base_dataset_yaml = str(Path(record.data_yaml).resolve())
        project.base_dataset_record_id = record.record_id
        project.base_image_fingerprints = [item.fingerprint for item in base.images]
        project.settings["base_class_count"] = len(base.classes)
        project.output_root = str(ProjectStorageLayout.current().outputs / "datasets")
        project.name = f"{base.name}_increment"
        project.created_at = datetime.now().astimezone().isoformat()
        project.updated_at = project.created_at
        work_root = ProjectStorageLayout.current().outputs / "annotation_projects"
        work_root.mkdir(parents=True, exist_ok=True)
        self.project_path = work_root / f"{project.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.project = project
        project.save(self.project_path)
        self.source_edit.setText(project.source_dir); self.output_edit.setText(project.output_root)
        self._load_classes(); self.class_section.setVisible(True); self.append_source_btn.setEnabled(True)
        self.scan_summary.setText(self._scan_summary_text("已创建扩充项目"))
        self._refresh_sequences(); self._activate_current_sequence(reset_filter=True)
        self.tabs.setCurrentIndex(0)

    def _append_source_directory(self) -> None:
        if self.project is None:
            QMessageBox.information(self, "请先建立项目", "请先扫描图片或打开已有标注项目。")
            return
        path = QFileDialog.getExistingDirectory(self, "选择要追加的新图片文件夹", self.project.source_dir)
        if not path:
            return
        self.service = AnnotationService(GroundingDinoBackend())

        def task(progress):
            progress(0, 1, "正在计算新增图片指纹并去重...")
            result = self.service.append_directory(self.project, Path(path))
            progress(1, 1, "新增图片扫描完成")
            return result

        self._run_task(task, self._append_images_ready, "追加图片")

    def _append_images_ready(self, result: AppendImagesResult) -> None:
        if self.project and self.project_path:
            self.project.save(self.project_path)
        self.scan_summary.setText(
            f"新增 {result.added} 张，跳过重复 {result.duplicates} 张，读取失败 {result.unreadable} 张；"
            f"项目共 {len(self.project.images) if self.project else 0} 张"
        )
        self._refresh_sequences(); self._activate_current_sequence(reset_filter=True)
        self.tabs.setCurrentIndex(0 if result.added == 0 else 1)

    def _scan_summary_text(self, prefix: str) -> str:
        if not self.project:
            return f"{prefix} 0 张图片"
        counts = " / ".join(str(len(item.image_fingerprints)) for item in self.project.sequences) or "0"
        orientation_note = "，已按画面方向自动分段" if any("+orientation" in item.grouping_source for item in self.project.sequences) else ""
        return f"{prefix} {len(self.project.images)} 张图片，分为 {len(self.project.sequences)} 段（各段 {counts} 帧）{orientation_note}"

    def _add_class_row(
        self, name: str = "", description: str = "", prompt: str = "", refs: str = "",
        threshold: float | None = None, class_id: str = "", prompt_mode: str = "auto",
        translation_backend: str = "glossary",
    ) -> None:
        self._loading_class_table = True
        try:
            row = self.class_table.rowCount(); self.class_table.insertRow(row)
            name_item = QTableWidgetItem(name); name_item.setData(Qt.ItemDataRole.UserRole, class_id)
            status = QTableWidgetItem("已自动翻译" if prompt and prompt_mode == "auto" else ("手动英文" if prompt else "待翻译"))
            status.setData(Qt.ItemDataRole.UserRole, prompt_mode); status.setData(Qt.ItemDataRole.UserRole + 1, translation_backend)
            self.class_table.setItem(row, 0, name_item)
            self.class_table.setItem(row, 1, QTableWidgetItem(description))
            self.class_table.setItem(row, 2, status)
            self.class_table.setItem(row, 3, QTableWidgetItem(prompt))
            self.class_table.setItem(row, 4, QTableWidgetItem(refs))
            self.class_table.setItem(row, 5, QTableWidgetItem(str(threshold if threshold is not None else self.settings.annotation_similarity_threshold)))
        finally:
            self._loading_class_table = False

    def _class_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading_class_table: return
        row = item.row(); status = self.class_table.item(row, 2)
        if status is None: return
        self._loading_class_table = True
        try:
            if item.column() in {0, 1}:
                status.setText("待翻译"); status.setData(Qt.ItemDataRole.UserRole, "auto")
                self.class_table.item(row, 3).setText("")
            elif item.column() == 3:
                status.setText("手动英文" if item.text().strip() else "待翻译")
                status.setData(Qt.ItemDataRole.UserRole, "manual" if item.text().strip() else "auto")
                status.setData(Qt.ItemDataRole.UserRole + 1, "manual" if item.text().strip() else "glossary")
        finally:
            self._loading_class_table = False

    def _toggle_setup_advanced(self, checked: bool) -> None:
        self.setup_advanced_panel.setVisible(checked)
        for column in (3, 4, 5): self.class_table.setColumnHidden(column, not checked)
        self.advanced_toggle.setText("隐藏高级设置" if checked else "显示高级设置")

    def _remove_class_row(self) -> None:
        rows = sorted({item.row() for item in self.class_table.selectedItems()}, reverse=True)
        locked = int(self.project.settings.get("base_class_count", 0)) if self.project else 0
        blocked = [row for row in rows if row < locked]
        if blocked:
            QMessageBox.information(self, "基础类别已锁定", "扩充数据集不能删除基础类别，只能在末尾增加新类别。")
        for row in rows:
            if row >= locked:
                self.class_table.removeRow(row)

    def _add_reference_images(self) -> None:
        row = self.class_table.currentRow()
        if row < 0: QMessageBox.information(self, "选择类别", "请先选择一个类别行。"); return
        paths, _ = QFileDialog.getOpenFileNames(self, "选择目标对象裁剪图", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if paths: self.class_table.item(row, 4).setText(";".join(paths))

    def _restore_auto_prompt(self) -> None:
        row = self.class_table.currentRow()
        if row < 0: QMessageBox.information(self, "选择对象", "请先选择一个对象行。"); return
        self._loading_class_table = True
        try:
            self.class_table.item(row, 3).setText("")
            status = self.class_table.item(row, 2); status.setText("待翻译"); status.setData(Qt.ItemDataRole.UserRole, "auto"); status.setData(Qt.ItemDataRole.UserRole + 1, "glossary")
        finally:
            self._loading_class_table = False

    def _import_translation_package(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入离线中文翻译包", "", "Argos model (*.argosmodel)")
        if not path: return
        try:
            self.translation_backend.install_package(Path(path)); self.translation_install_btn.setVisible(False)
            QMessageBox.information(self, "翻译组件已安装", "离线中文翻译组件已校验并安装。")
        except Exception as exc: QMessageBox.warning(self, "翻译包不可用", str(exc))

    def _install_translation_model(self) -> None:
        self._translation_cancelled = False
        self.translation_cancel_btn.setVisible(True); self.translation_progress.setVisible(True)
        self._run_task(
            lambda progress: self.translation_backend.download_and_install(progress, lambda: self._translation_cancelled),
            lambda _value: self._translation_model_ready(),
            "本地中文翻译组件",
        )

    def _translation_model_ready(self) -> None:
        self.translation_install_btn.setVisible(False); self.translation_cancel_btn.setVisible(False); self.translation_progress.setVisible(False); self.annotation_status.setText("本地中文翻译组件已安装")
        self.tabs.setCurrentIndex(0)

    def _classes_from_table(self) -> list[ClassSpec]:
        classes: list[ClassSpec] = []
        for row in range(self.class_table.rowCount()):
            name_item = self.class_table.item(row, 0); description_item = self.class_table.item(row, 1)
            name = name_item.text().strip() if name_item else ""; description = description_item.text().strip() if description_item else ""
            if not name and not description: continue
            if not name: raise ValueError(f"第 {row + 1} 行缺少对象名称")
            class_id = str(name_item.data(Qt.ItemDataRole.UserRole) or "")
            status_item = self.class_table.item(row, 2); prompt_mode = str(status_item.data(Qt.ItemDataRole.UserRole) or "auto")
            manual_prompt = self.class_table.item(row, 3).text().strip() if self.class_table.item(row, 3) else ""
            try:
                if prompt_mode == "manual" and manual_prompt and not any("\u3400" <= char <= "\u9fff" for char in manual_prompt):
                    prompt = normalize_detection_prompt(manual_prompt); backend = "manual"
                elif manual_prompt and any("\u3400" <= char <= "\u9fff" for char in manual_prompt):
                    translated = self.prompt_translator.translate(name, manual_prompt); prompt = translated.prompt; backend = translated.backend
                elif not any("\u3400" <= char <= "\u9fff" for char in (description or name)):
                    prompt = normalize_detection_prompt(description or name); backend = "glossary"
                else:
                    translated = self.prompt_translator.translate(name, description); prompt = translated.prompt; backend = translated.backend
                self._loading_class_table = True
                self.class_table.item(row, 3).setText(prompt); status_item.setText("已自动翻译" if backend != "manual" else "手动英文")
                status_item.setData(Qt.ItemDataRole.UserRole, "auto" if backend != "manual" else "manual"); status_item.setData(Qt.ItemDataRole.UserRole + 1, backend)
            except TranslationModelRequired:
                status_item.setText("需安装本地翻译"); self.translation_install_btn.setVisible(True)
                raise
            finally:
                self._loading_class_table = False
            refs = [item for item in (self.class_table.item(row, 4).text().split(";") if self.class_table.item(row, 4) else []) if item]
            try: threshold = float(self.class_table.item(row, 5).text())
            except (AttributeError, ValueError): threshold = self.similarity_threshold_spin.value()
            kwargs = {"name": name, "text_prompt": prompt, "reference_images": refs, "similarity_threshold": threshold, "source_description": description or name, "prompt_mode": "auto" if backend != "manual" else "manual", "translation_backend": backend}
            if class_id: kwargs["class_id"] = class_id
            item = ClassSpec(**kwargs); item.validate(); classes.append(item)
        return classes

    def _confirm_classes(self) -> None:
        try:
            project = self._ensure_project(); new_classes = self._classes_from_table(); old_by_name = {item.name.casefold(): item.class_id for item in project.classes}
            locked = int(project.settings.get("base_class_count", 0))
            if locked:
                expected = [(item.class_id, item.name) for item in project.classes[:locked]]
                actual = [(item.class_id, item.name) for item in new_classes[:locked]]
                if actual != expected:
                    raise ValueError("基础类别名称、顺序和 ID 已锁定；只能在末尾添加新类别")
            for item in new_classes:
                if item.name.casefold() in old_by_name and not self.class_table.findItems(item.name, Qt.MatchFlag.MatchExactly)[0].data(Qt.ItemDataRole.UserRole): item.class_id = old_by_name[item.name.casefold()]
            for row, item in enumerate(new_classes):
                if self.class_table.item(row, 0):
                    self.class_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, item.class_id)
            project.classes = new_classes; project.classes_confirmed = True; project.validate_for_annotation(); project.save(self.project_path); self._refresh_class_combo(); self.tabs.setCurrentIndex(1); self.annotation_status.setText(f"已确认 {len(new_classes)} 个对象，请选择清晰帧")
        except TranslationModelRequired as exc:
            QMessageBox.information(self, "需要本地翻译组件", str(exc))
        except Exception as exc: QMessageBox.warning(self, "对象无法确认", str(exc))

    def _load_classes(self) -> None:
        self.class_table.setRowCount(0)
        if self.project:
            locked = int(self.project.settings.get("base_class_count", 0))
            for row, item in enumerate(self.project.classes):
                self._add_class_row(item.name, item.source_description or item.name, item.text_prompt, ";".join(item.reference_images), item.similarity_threshold, item.class_id, item.prompt_mode, item.translation_backend)
                if row < locked and self.class_table.item(row, 0):
                    name_item = self.class_table.item(row, 0)
                    name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._refresh_class_combo()

    def _refresh_class_combo(self) -> None:
        self.class_combo.clear()
        for item in self.project.classes if self.project else []: self.class_combo.addItem(item.name, item.class_id)
        self._canvas_class_changed()

    def _set_api_key(self) -> None:
        endpoint = self.api_base_edit.text().strip()
        if not endpoint: QMessageBox.warning(self, "缺少地址", "请先填写视觉 API Base URL。"); return
        key, ok = QInputDialog.getText(self, "设置 API 密钥", "API 密钥", QLineEdit.EchoMode.Password)
        if ok:
            try: self.credential_store.set_api_key(endpoint, key); QMessageBox.information(self, "密钥已保存", "密钥已保存到系统凭据管理器，不会写入配置或日志。")
            except Exception as exc: QMessageBox.warning(self, "保存失败", str(exc))

    def _vision_backend(self) -> OpenAICompatibleVisionBackend:
        endpoint, model = self.api_base_edit.text().strip(), self.api_model_edit.text().strip()
        if not self.api_enabled.isChecked(): raise ValueError("请先启用视觉 API")
        key = self.credential_store.get_api_key(endpoint)
        return OpenAICompatibleVisionBackend(endpoint, model, key, self.settings.vision_api_timeout, cancel_check=lambda: bool(self.service and self.service._cancel.is_set()))

    def _confirm_cloud(self, count: int, purpose: str, requests: int | None = None) -> bool:
        requests = count if requests is None else requests
        return QMessageBox.question(self, "确认上传图片", f"{purpose}\n服务：{self.api_base_edit.text().strip()}\n模型：{self.api_model_edit.text().strip()}\n图片：{count} 张，预计 {requests} 次请求。\n\n是否允许本次上传？", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _suggest_classes(self) -> None:
        try:
            project = self._ensure_project()
            if not project.images: AnnotationService(GroundingDinoBackend()).scan(project)
            paths = representative_images(project.images)
            backend = self._vision_backend()
            if not self._confirm_cloud(len(paths), "视觉 API 将分析代表图片并建议类别。", requests=1) : return
            self._run_task(lambda progress: backend.suggest_classes(paths), self._suggestions_ready, "视觉 API 类别建议")
        except Exception as exc: QMessageBox.warning(self, "无法建议类别", str(exc))

    def _suggestions_ready(self, value) -> None:
        for item in value: self._add_class_row(item["name"], item["name"], prompt=item["prompt"], prompt_mode="manual", translation_backend="manual")
        self.tabs.setCurrentIndex(0); QMessageBox.information(self, "建议已生成", "建议已加入表格。请合并、改名或删除后点击“确认类别与提示词”。")

    def _capability_probe(self) -> AnnotationCapabilityProbe:
        return AnnotationCapabilityProbe(
            ProjectStorageLayout.current(),
            self.settings.python_executable,
            grounding_model=self.settings.annotation_grounding_model,
            sam2_model=self.settings.annotation_sam2_model,
            clip_model=self.settings.annotation_clip_model,
            cache_dir=Path(self.settings.annotation_cache_dir),
            clip_required=self._project_requires_clip(),
            vision_api_configured=bool(
                self.settings.vision_api_enabled
                and self.settings.vision_api_base_url
                and self.settings.vision_api_model
            ),
        )

    def _refresh_capabilities(self) -> None:
        if self.capability_thread and self.capability_thread.isRunning():
            return
        self.capability_refresh_btn.setEnabled(False)
        self.capability_python_label.setText("正在快速检查；不会加载模型或联网...")
        thread = QThread(self)
        worker = CapabilityProbeWorker(self._capability_probe())
        self.capability_thread = thread; self.capability_worker = worker
        worker.moveToThread(thread); thread.started.connect(worker.run)
        worker.finished.connect(self._capabilities_ready); worker.finished.connect(thread.quit)
        worker.failed.connect(self._capabilities_failed); worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._capability_thread_finished(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _capability_thread_finished(self, thread: QThread) -> None:
        if self.capability_thread is thread:
            self.capability_thread = None; self.capability_worker = None
            self.capability_refresh_btn.setEnabled(True)

    def _capabilities_failed(self, message: str) -> None:
        self.capability_python_label.setText(f"快速检测失败：{message}")

    def _capabilities_ready(self, snapshot: AnnotationCapabilitySnapshot) -> None:
        self.capability_snapshot = snapshot
        device = "、".join(snapshot.cuda_devices) if snapshot.cuda_devices else "无可用 CUDA GPU"
        self.capability_python_label.setText(
            f"训练/SAM2 Python：{snapshot.python_executable or '未配置'} · "
            f"Torch {snapshot.torch_version or '-'} · {device}"
        )
        for capability, status in snapshot.capabilities.items():
            name, label, verify = self.capability_rows[capability]
            name.setText(status.label)
            label.setText(f"{status.state_label} · {status.role}")
            label.setToolTip("\n".join(item for item in (status.detail, status.model_path) if item))
            verify.setEnabled(status.state in {"installed_unverified", "verified", "not_required"})
        self.capability_overview_label.setText(" · ".join(
            f"{snapshot.get(item).label}：{snapshot.get(item).state_label}"
            for item in ("grounding_dino", "sam2", "clip", "translation")
        ))
        self.capability_prepare_btn.setEnabled(any(
            item.state in {"model_missing", "corrupt"}
            for key, item in snapshot.capabilities.items() if key != "vision_api"
        ))
        self.capabilitiesChanged.emit(snapshot)

    def _verify_capabilities(self, capabilities: tuple[CapabilityId, ...] | None = None) -> None:
        snapshot = self.capability_snapshot
        if snapshot is None:
            QMessageBox.information(self, "尚未检测", "请先完成快速检测。")
            return
        selected = capabilities or ("grounding_dino", "sam2", "clip", "translation")
        blocked = [snapshot.get(item) for item in selected if not snapshot.get(item).usable]
        if blocked:
            QMessageBox.warning(
                self, "暂时无法验证",
                "\n".join(f"{item.label}：{item.state_label}，{item.detail}" for item in blocked),
            )
            return
        self.capability_token = CapabilityCancellationToken()
        service = AnnotationCapabilityVerificationService(ProjectStorageLayout.current())
        self._run_task(
            lambda progress: service.verify(snapshot, selected, self.capability_token, progress),
            self._capability_verification_ready,
            "自动标注模型离线验证",
        )

    def _capability_verification_ready(self, report) -> None:
        failures = [item for item in report.results if not item.success]
        if failures:
            QMessageBox.warning(
                self, "部分模型验证失败",
                "\n".join(f"{item.capability}：{item.detail}" for item in failures),
            )
        else:
            QMessageBox.information(self, "验证完成", "所选自动标注组件均已通过离线冒烟验证。")
        self.capability_token = None
        self._refresh_capabilities()

    def _prepare_missing_models(self) -> None:
        snapshot = self.capability_snapshot
        if snapshot is None:
            QMessageBox.information(self, "尚未检测", "请先完成快速检测。")
            return
        visual = {
            "grounding_dino": self.settings.annotation_grounding_model,
            "sam2": self.settings.annotation_sam2_model,
            "clip": self.settings.annotation_clip_model,
        }
        models = {
            key: value for key, value in visual.items()
            if snapshot.get(key).state in {"model_missing", "corrupt"}
        }
        needs_translation = snapshot.get("translation").state in {"model_missing", "corrupt"}
        if not models and not needs_translation:
            QMessageBox.information(self, "无需准备", "本地模型文件已经完整；可点击“深度验证全部”确认实际推理能力。")
            return
        total_bytes = sum(MODEL_DOWNLOAD_BYTES[key] for key in models)
        if needs_translation: total_bytes += MODEL_DOWNLOAD_BYTES["translation"]
        names = [snapshot.get(key).label for key in models]
        if needs_translation: names.append(snapshot.get("translation").label)
        answer = QMessageBox.question(
            self, "确认模型下载",
            f"将准备：{'、'.join(names)}\n预计最多下载约 {total_bytes / 2**20:.0f} MiB。\n"
            "下载只会在确认后开始，完成后仍需单独深度验证。是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.capability_token = CapabilityCancellationToken()
        service = AnnotationModelPreparationService(Path(self.settings.annotation_cache_dir), self.settings.annotation_hf_endpoint)

        def prepare(progress):
            result = service.prepare(models, self.capability_token, progress)
            if needs_translation:
                self.translation_backend.download_and_install(progress, lambda: bool(self.capability_token and self.capability_token.cancelled))
            return result

        self._run_task(prepare, self._capability_preparation_ready, "自动标注模型下载")

    def _capability_preparation_ready(self, _result) -> None:
        self.capability_token = None
        QMessageBox.information(self, "模型准备完成", "模型文件已保存，但尚未加载。请点击“深度验证全部”确认可用性。")
        self._refresh_capabilities()

    def _check_dependencies(self) -> None:
        environment = check_annotation_environment(self.settings.python_executable)
        packages = environment["packages"]
        missing = [name for name, ready in packages.items() if not ready]
        lines = [
            "依赖状态：" + ("完整" if not missing else "缺少 " + "、".join(missing)),
            f"Torch：{environment['torch_version'] or '-'}",
            f"Transformers：{environment['transformers_version'] or '-'}",
            f"Safetensors：{environment['safetensors_version'] or '-'}",
            "模型加载策略：强制 safetensors（不会调用不安全的 torch.load BIN 权重）",
        ]
        QMessageBox.information(self, "标注依赖与安全状态", "\n".join(lines))

    def _install_dependencies(self) -> None:
        if self.dependency_process and self.dependency_process.state() != QProcess.ProcessState.NotRunning: return
        if QMessageBox.question(self, "安装标注依赖", f"将在配置的 Python 环境安装：\n{' '.join(annotation_install_args()[3:])}\n\nTorch 已存在时不会重复安装。是否继续？") != QMessageBox.StandardButton.Yes: return
        self.dependency_process = QProcess(self); self.dependency_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); self.dependency_process.readyReadStandardOutput.connect(lambda: self.log.emit(bytes(self.dependency_process.readAllStandardOutput()).decode("utf-8", errors="replace"))); self.dependency_process.finished.connect(lambda code, _: QMessageBox.information(self, "安装结果", "安装完成" if code == 0 else f"安装失败，退出码 {code}")); self.dependency_process.start(self.settings.python_executable, annotation_install_args())

    def _project_requires_clip(self) -> bool:
        if self.project and self.project.classes:
            return any(item.reference_images for item in self.project.classes)
        return any(
            self.class_table.item(row, 2) and self.class_table.item(row, 2).text().strip()
            for row in range(self.class_table.rowCount())
        )

    def _make_service(self, include_reference_filter: bool | None = None) -> AnnotationService:
        self.apply_settings_to_model(save=True)
        base = GroundingDinoBackend(self.settings.annotation_grounding_model, Path(self.settings.annotation_cache_dir), self.settings.annotation_candidate_box_threshold, self.settings.annotation_text_threshold, self.settings.annotation_nms_iou, self.settings.annotation_hf_endpoint)
        detector = TiledDetectionBackend(
            base,
            self.settings.annotation_tile_size,
            self.settings.annotation_tile_overlap,
            self.settings.annotation_nms_iou,
            ProjectStorageLayout.from_project(self.settings_path.parent, self.settings.data_root).temp,
        )
        return AnnotationService(detector, None)

    def _prepare_models(self) -> None:
        self._prepare_missing_models()

    def _start_annotation(self) -> None:
        try:
            self._require_capability("grounding_dino")
            project = self._ensure_project(); project.validate_for_annotation()
            if any(item.reference_images for item in project.classes):
                self._require_capability("clip")
            if not project.images: self._scan_images()
            record = self._current_record()
            if record is None: raise ValueError("请先在序列中选择需要推荐种子或修补断裂的帧")
            self.service = self._make_service(any(item.reference_images for item in project.classes)); self.project_path = self.project_path or self._project_file()
            self._run_task(lambda progress: self.service.annotate(project, self.project_path, progress, True, [record]), self._annotation_ready, "切片候选检测")
        except Exception as exc: QMessageBox.warning(self, "无法开始标注", str(exc))

    def _review_risks(self) -> None:
        try:
            project = self._ensure_project(); records = select_risk_records(project.images)
            if not records: QMessageBox.information(self, "无需复核", "当前没有可复核图片。"); return
            backend = self._vision_backend()
            if not self._confirm_cloud(len(records), "视觉 API 将优先复核低置信度、无目标、类别冲突及抽样图片。") : return
            self.service = self.service or self._make_service(False); self.project_path = self.project_path or self._project_file()
            self._run_task(lambda progress: self.service.review_with_api(project, backend, records, self.project_path, progress), lambda _: self._annotation_ready(project), "API 复核")
        except Exception as exc: QMessageBox.warning(self, "无法开始复核", str(exc))

    def _refresh_sequences(self) -> None:
        current = self.sequence_combo.currentData() if hasattr(self, "sequence_combo") else None
        self.sequence_combo.blockSignals(True); self.sequence_combo.clear()
        for sequence in self.project.sequences if self.project else []:
            status = self.workflow_controller.sequence_status(self.project, sequence)
            first = self.project.image_by_fingerprint.get(sequence.image_fingerprints[0]) if sequence.image_fingerprints else None
            orientation = frame_orientation(first.width, first.height) if first else ""
            orientation_label = {"portrait": "竖屏", "landscape": "横屏", "square": "方形"}.get(orientation, "")
            split_label = " · 方向分段" if "+orientation" in sequence.grouping_source else ""
            self.sequence_combo.addItem(f"{sequence.name} · {orientation_label}{split_label} · {status} · {len(sequence.image_fingerprints)} 帧", sequence.sequence_id)
        index = self.sequence_combo.findData(current)
        self.sequence_combo.setCurrentIndex(index if index >= 0 else (0 if self.sequence_combo.count() else -1))
        self.sequence_combo.blockSignals(False); self._refresh_tracks(); self._refresh_workflow()

    def _refresh_tracks(self) -> None:
        current = self.track_combo.currentData() if hasattr(self, "track_combo") else None
        sequence_id = str(self.sequence_combo.currentData() or "")
        self.track_combo.blockSignals(True); self.track_combo.clear()
        for track in self.project.tracks if self.project else []:
            if track.sequence_id != sequence_id: continue
            class_name = self.project.class_by_id.get(track.class_id).name if track.class_id in self.project.class_by_id else "未知"
            self.track_combo.addItem(f"{class_name} · {track.review_status} · 异常 {len(track.flagged_frames)}", track.track_id)
        index = self.track_combo.findData(current)
        self.track_combo.setCurrentIndex(index if index >= 0 else (0 if self.track_combo.count() else -1))
        self.track_combo.blockSignals(False)

    def _set_filter_silently(self, text: str) -> None:
        if self.filter_combo.currentText() == text:
            return
        previous = self.filter_combo.blockSignals(True)
        try:
            self.filter_combo.setCurrentText(text)
        finally:
            self.filter_combo.blockSignals(previous)

    def _ensure_compatible_filter(self) -> None:
        mode = self.filter_combo.currentText()
        track = self._current_track()
        incompatible = (
            mode == "轨迹关键帧" and (track is None or not track.frames)
        ) or (
            mode == "轨迹异常" and (track is None or not track.flagged_frames)
        )
        if incompatible:
            self._set_filter_silently("当前序列")

    def _current_sequence(self) -> SequenceSpec | None:
        sequence_id = str(self.sequence_combo.currentData() or "")
        return next((item for item in self.project.sequences if item.sequence_id == sequence_id), None) if self.project else None

    def _activate_current_sequence(self, reset_filter: bool) -> None:
        if reset_filter:
            self._set_filter_silently("当前序列")
        self._refresh_tracks()
        self._ensure_compatible_filter()
        self._refresh_image_list()
        sequence = self._current_sequence()
        if sequence:
            self.annotation_status.setText(f"{sequence.name}：共 {len(sequence.image_fingerprints)} 张，请从左侧选择一张清晰帧")

    def _sequence_changed(self, _index: int = -1) -> None:
        self._activate_current_sequence(reset_filter=True)

    def _track_changed(self, _index: int = -1) -> None:
        self._refresh_image_list(); self._refresh_workflow()

    def _current_track(self) -> ObjectTrack | None:
        track_id = str(self.track_combo.currentData() or "")
        return next((item for item in self.project.tracks if item.track_id == track_id), None) if self.project else None

    def _task_is_running(self) -> bool:
        return bool(self.task_thread and self.task_thread.isRunning())

    def _refresh_workflow(self) -> None:
        if not hasattr(self, "workflow_primary_btn"): return
        record = self._current_record() if hasattr(self, "image_list") else None
        view = self.workflow_controller.derive(self.project, record, self._current_track(), self._task_is_running())
        steps = []
        for index, text in enumerate(self.workflow_controller.STEPS, start=1):
            steps.append(f"<b>{text}</b>" if index == view.step_index else text)
        self.workflow_steps_label.setText("&nbsp;&nbsp;→&nbsp;&nbsp;".join(steps))
        self.workflow_title.setText(view.title); self.workflow_instruction.setText(view.instruction)
        self.workflow_primary_btn.setText(view.primary_label); self.workflow_primary_btn.setEnabled(view.primary_enabled)
        if hasattr(self, "next_action_banner"):
            guide_id = "review_anomalies" if view.stage == AnnotationWorkflowStage.REVIEW else "annotation_basics"
            self.next_action_banner.set_action(view.title, view.instruction, "定位当前操作", guide_id)
        self.candidate_action_btn.setVisible(view.show_candidate_action and not self._task_is_running())
        if record and record.candidate_detections:
            self.candidate_action_btn.setText("采用最佳候选")
        else:
            self.candidate_action_btn.setText("帮我找候选")
        self.review_filter_widget.setVisible(view.show_review_filters)
        self.edit_toolbar_widget.setVisible(not self._task_is_running())
        self.frame_review_widget.setVisible(view.stage == AnnotationWorkflowStage.REVIEW and not self._task_is_running())
        self._refresh_frame_review_actions()
        self.more_actions_btn.setVisible(not self._task_is_running())
        self.cancel_btn.setVisible(self._task_is_running()); self.annotation_progress.setVisible(self._task_is_running())

    def _focus_next_action(self) -> None:
        if not self.project:
            self.tabs.setCurrentIndex(0); self.source_edit.setFocus(); return
        self.tabs.setCurrentIndex(1)
        self.workflow_primary_btn.setFocus()

    def _workflow_primary_action(self) -> None:
        view = self.workflow_controller.derive(self.project, self._current_record(), self._current_track(), self._task_is_running())
        if view.stage == AnnotationWorkflowStage.READY_TO_TRACK:
            if self._current_track() is None and self._set_track_seed() is None: return
            self._propagate_track()
        elif view.stage == AnnotationWorkflowStage.REVIEW:
            self._accept_track()
        elif view.stage == AnnotationWorkflowStage.ACCEPTED:
            self._select_next_sequence()
        elif view.stage == AnnotationWorkflowStage.DRAW_BOX:
            self.canvas.setFocus(); self.annotation_status.setText("请在图片上按住鼠标拖动，框住目标")

    def _candidate_action(self) -> None:
        record = self._current_record()
        if record and record.candidate_detections: self._use_best_candidate()
        else: self._start_annotation()

    def _select_next_sequence(self) -> None:
        if not self.project: return
        current = self.sequence_combo.currentIndex()
        count = self.sequence_combo.count()
        for offset in range(1, count + 1):
            index = (current + offset) % count
            sequence_id = str(self.sequence_combo.itemData(index) or "")
            sequence = next((item for item in self.project.sequences if item.sequence_id == sequence_id), None)
            if sequence and self.workflow_controller.sequence_status(self.project, sequence) != "已完成":
                self.sequence_combo.setCurrentIndex(index); return
        self.tabs.setCurrentIndex(2)

    def _use_best_candidate(self) -> None:
        record = self._current_record()
        if not record or not record.candidate_detections:
            QMessageBox.information(self, "没有候选", "当前帧没有切片检测候选，请在清晰帧上手动画框。")
            return
        candidate = max(record.candidate_detections, key=lambda item: item.confidence)
        candidate = copy.deepcopy(candidate); candidate.source = "track_seed"
        self.canvas.add_detection(candidate)
        self.annotation_status.setText("已采用最佳候选，可继续精调；确认后点击“开始自动跟踪本段”")

    def _set_track_seed(self) -> ObjectTrack | None:
        try:
            project = self._ensure_project(); record = self._current_record()
            if record is None or not record.sequence_id: raise ValueError("请先选择序列中的一张图片")
            detection = record.detections[self.canvas.selected] if 0 <= self.canvas.selected < len(record.detections) else (record.detections[-1] if record.detections else None)
            if detection is None: raise ValueError("请先在清晰帧上画出目标框，或采用一个切片候选")
            sequence = next(item for item in project.sequences if item.sequence_id == record.sequence_id)
            frame_index = sequence.image_fingerprints.index(record.fingerprint)
            track = self._current_track()
            if track is None or track.class_id != detection.class_id:
                track = ObjectTrack(record.sequence_id, detection.class_id); project.tracks.append(track)
            is_correction = bool(track.seeds)
            seed_box = normalize_int_box(detection.box, record.width, record.height)
            detection.x1, detection.y1, detection.x2, detection.y2 = seed_box
            track.seeds.append(TrackSeed(frame_index, record.fingerprint, seed_box, is_correction))
            detection.source = "track_seed"; detection.track_id = track.track_id
            project.save(self.project_path); self._refresh_tracks(); self.track_combo.setCurrentIndex(self.track_combo.findData(track.track_id))
            self.annotation_status.setText(f"已设置{'修正' if is_correction else '初始'}种子：第 {frame_index + 1} 帧")
            self._refresh_workflow(); return track
        except Exception as exc:
            QMessageBox.warning(self, "无法设置种子", str(exc)); return None

    def _propagate_track(self, local_seed_frame: int | None = None) -> None:
        try:
            self._require_capability("sam2")
            if isinstance(local_seed_frame, bool): local_seed_frame = None
            project = self._ensure_project(); track = self._current_track()
            if track is None: raise ValueError("请先设置轨迹种子")
            appearance = None
            class_spec = project.class_by_id.get(track.class_id)
            if class_spec and class_spec.reference_images:
                self._require_capability("clip")
                appearance = ClipReferenceFilter(self.settings.annotation_clip_model, Path(self.settings.annotation_cache_dir), self.settings.annotation_hf_endpoint)
            backend = Sam2VideoBackend(self.settings.annotation_sam2_model, Path(self.settings.annotation_cache_dir), self.settings.annotation_hf_endpoint)
            self.track_service = TrackService(backend, appearance)
            local_seed = local_seed_frame
            if local_seed is None:
                local_seed = track.seeds[-1].frame_index if track.seeds and track.seeds[-1].is_correction else None
            self._run_task(
                lambda progress: self.track_service.propagate_track(project, track, self.project_path, progress, local_seed),
                lambda _value: self._track_ready(track),
                "SAM2 轨迹传播",
            )
        except Exception as exc: QMessageBox.warning(self, "无法传播轨迹", str(exc))

    def _require_capability(self, capability: CapabilityId) -> None:
        if self.capability_snapshot is None:
            raise RuntimeError("自动标注能力仍在快速检测，请稍候重试")
        require_capability(self.capability_snapshot, capability)

    def _track_ready(self, track: ObjectTrack) -> None:
        self.annotation_status.setText(f"轨迹传播完成：{len(track.frames)} 帧，异常 {len(track.flagged_frames)} 帧")
        self._refresh_tracks(); self.filter_combo.setCurrentText("轨迹关键帧"); self._refresh_sequences(); self._refresh_workflow()

    def _current_track_frame(self) -> TrackFrame | None:
        track, record = self._current_track(), self._current_record()
        return TrackService.frame_for(track, record.fingerprint) if track and record else None

    def _refresh_frame_review_actions(self) -> None:
        if not hasattr(self, "frame_review_summary"): return
        track, frame = self._current_track(), self._current_track_frame()
        if track is None:
            self.frame_review_summary.setText("逐帧审核")
            for button in (self.confirm_frame_btn, self.correct_frame_btn, self.invisible_frame_btn): button.setEnabled(False)
            return
        accepted = sum(item.review_status == "accepted" for item in track.frames)
        rejected = sum(item.review_status == "rejected" for item in track.frames)
        self.frame_review_summary.setText(f"待处理异常 {len(track.flagged_frames)} · 已确认 {accepted} · 目标不可见 {rejected}")
        dirty = self.canvas.track_box_dirty
        has_box = self.canvas.track_detection is not None
        self.confirm_frame_btn.setEnabled(bool(frame and frame.box is not None and not dirty and frame.review_status != "accepted"))
        self.correct_frame_btn.setEnabled(bool(frame and has_box and dirty))
        self.invisible_frame_btn.setEnabled(bool(frame and frame.review_status != "rejected"))

    def _confirm_current_frame(self) -> None:
        track, record = self._current_track(), self._current_record()
        if not self.project or not self.project_path or not track or not record: return
        try:
            TrackService.confirm_frame(track, record.fingerprint); self.project.save(self.project_path)
            self.annotation_status.setText("本帧轨迹框已确认")
            self._refresh_tracks(); self._refresh_sequences(); self._refresh_image_list(); self._refresh_workflow()
        except Exception as exc: QMessageBox.warning(self, "无法确认本帧", str(exc))

    def _correct_current_frame(self) -> None:
        track, record, detection = self._current_track(), self._current_record(), self.canvas.track_detection
        if not self.project or not self.project_path or not track or not record or detection is None: return
        try:
            box = normalize_int_box(detection.box, record.width, record.height)
            frame = TrackService.frame_for(track, record.fingerprint)
            if frame is None: raise ValueError("当前图片不属于所选轨迹")
            TrackService.upsert_correction_seed(track, frame.frame_index, record.fingerprint, box)
            record.review_status = "unreviewed"; record.excluded_reason = ""
            self.project.save(self.project_path)
            self.annotation_status.setText(f"已保存第 {frame.frame_index + 1} 帧修正种子，正在局部重新跟踪")
            self._propagate_track(frame.frame_index)
        except Exception as exc: QMessageBox.warning(self, "无法修正本帧", str(exc))

    def _reject_current_frame(self) -> None:
        track, record = self._current_track(), self._current_record()
        if not self.project or not self.project_path or not track or not record: return
        answer = QMessageBox.question(
            self, "确认目标不可见", "确认本帧中目标完全不可见吗？该图片将安全排除，不会作为空标签负样本导出。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes: return
        try:
            TrackService.reject_frame(track, record.fingerprint)
            record.detections = [item for item in record.detections if item.track_id != track.track_id]
            record.excluded_reason = "target_not_visible"; record.true_negative = False
            self.project.save(self.project_path); self.annotation_status.setText("本帧已标记为目标不可见，将从训练数据中排除")
            self._refresh_tracks(); self._refresh_sequences(); self._refresh_image_list(); self._refresh_workflow()
        except Exception as exc: QMessageBox.warning(self, "无法标记本帧", str(exc))

    def _accept_track(self) -> None:
        track = self._current_track()
        if not self.project or track is None: return
        if track.flagged_frames:
            QMessageBox.warning(self, "仍有异常待处理", f"该轨迹还有 {len(track.flagged_frames)} 个异常帧。请使用“本帧正确、修正本帧或目标不可见”处理后再接受整段。")
            return
        try:
            TrackService.accept_track(self.project, track); self.project.save(self.project_path); self._refresh_tracks(); self._refresh_sequences(); self._refresh_image_list(); self._refresh_workflow()
        except Exception as exc: QMessageBox.warning(self, "无法接受轨迹", str(exc))

    def _reject_track(self) -> None:
        track = self._current_track()
        if not self.project or track is None: return
        TrackService.reject_track(self.project, track); self.project.save(self.project_path); self._refresh_tracks(); self._refresh_sequences(); self._refresh_image_list(); self._refresh_workflow()

    def _mark_true_negative(self) -> None:
        record = self._current_record()
        if not record: return
        if record.detections:
            QMessageBox.warning(self, "不能标记负样本", "当前图片仍有目标框，请先确认它确实不包含目标并删除框。")
            return
        record.true_negative = True; record.review_status = "approved"
        if self.project and self.project_path: self.project.save(self.project_path)
        self._refresh_image_list(); self._refresh_workflow()

    def _backfill_with_yolo(self) -> None:
        try:
            project = self._ensure_project()
            path, _ = QFileDialog.getOpenFileName(self, "选择第一版专用 YOLO best.pt", str(Path(project.output_root)), "PyTorch (*.pt)")
            if not path: return
            self.backfill_service = YoloBackfillService(UltralyticsYoloBackend(Path(path)))
            self._run_task(
                lambda progress: self.backfill_service.backfill(project, self.project_path, progress),
                self._backfill_ready,
                "专用 YOLO 回标",
            )
        except Exception as exc: QMessageBox.warning(self, "无法开始回标", str(exc))

    def _backfill_ready(self, result: dict[str, int]) -> None:
        self.annotation_status.setText(f"YOLO 回标完成：自动补全 {result['accepted']}，待审核 {result['needs_review']}")
        self._refresh_image_list(); self.tabs.setCurrentIndex(1)

    def _run_task(self, task, callback, task_name: str = "任务") -> None:
        if self.task_thread and self.task_thread.isRunning(): QMessageBox.information(self, "任务运行中", "请等待当前任务结束或先取消。"); return
        self.current_task_name = task_name
        self.task_thread = QThread(self); self.task_worker = TaskWorker(task); self.task_worker.moveToThread(self.task_thread); self.task_thread.started.connect(self.task_worker.run); self.task_worker.progress.connect(self._task_progress); self.task_worker.finished.connect(callback); self.task_worker.finished.connect(self.task_thread.quit); self.task_worker.failed.connect(self._task_failed); self.task_worker.failed.connect(self.task_thread.quit); self.task_thread.finished.connect(self._task_finished); self.task_thread.start(); self.cancel_btn.setEnabled(True); self.annotate_btn.setEnabled(False); self.annotation_progress.setVisible(True); self._refresh_workflow()

    def _task_progress(self, current: int, total: int, message: str) -> None:
        self.annotation_status.setText(message); self.annotation_progress.setRange(0, max(1, total)); self.annotation_progress.setValue(current)
        if self.current_task_name == "本地中文翻译组件":
            self.translation_progress.setRange(0, max(1, total)); self.translation_progress.setValue(current); self.translation_progress.setVisible(True)

    def _task_failed(self, message: str) -> None:
        self.annotation_status.setText(f"{self.current_task_name}失败：{message}")
        if self.current_task_name in {"自动标注模型离线验证", "自动标注模型下载"}:
            self.capability_token = None
            QTimer.singleShot(0, self._refresh_capabilities)
        if self.current_task_name == "本地中文翻译组件": self.translation_cancel_btn.setVisible(False)
        QMessageBox.warning(self, f"{self.current_task_name}失败", message)

    def _task_finished(self) -> None:
        if self.current_task_name == "本地中文翻译组件": self.translation_cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(False); self.annotate_btn.setEnabled(True); self.task_worker = None; self.task_thread = None; self.annotation_progress.setVisible(False); self._refresh_workflow()

    def _cancel_task(self) -> None:
        if self.service: self.service.cancel()
        if self.track_service: self.track_service.cancel()
        if self.backfill_service: self.backfill_service.cancel()
        if self.capability_token: self.capability_token.cancel()
        self._translation_cancelled = True
        self.annotation_status.setText("正在安全取消，当前进度将被保存...")

    def _annotation_ready(self, value) -> None:
        if isinstance(value, AnnotationProject): self.project = value
        self.annotation_status.setText("候选已生成，可采用最佳候选或继续手动画框"); self._refresh_image_list(); self.tabs.setCurrentIndex(1); self._refresh_workflow()

    def _visible_records(self) -> list[ImageRecord]:
        records = self.project.images if self.project else []; mode = self.filter_combo.currentText()
        if mode == "当前序列":
            sequence_id = str(self.sequence_combo.currentData() or "")
            return [item for item in records if item.sequence_id == sequence_id]
        if mode == "轨迹异常":
            track = self._current_track(); flagged = {item.image_fingerprint for item in track.flagged_frames} if track else set()
            return [item for item in records if item.fingerprint in flagged]
        if mode == "轨迹关键帧":
            track = self._current_track()
            if not track or not track.frames: return []
            ordered = sorted(track.frames, key=lambda item: item.frame_index)
            key_frames = {ordered[0].image_fingerprint, ordered[len(ordered) // 2].image_fingerprint, ordered[-1].image_fingerprint}
            key_frames.update(item.image_fingerprint for item in track.flagged_frames)
            return [item for item in records if item.fingerprint in key_frames]
        if mode == "未审核": return [item for item in records if item.review_status == "unreviewed"]
        if mode == "候选种子": return [item for item in records if item.candidate_detections]
        if mode == "低置信度": return [item for item in records if any(box.confidence < 0.45 for box in item.detections)]
        if mode == "无目标": return [item for item in records if item.processed and not item.detections]
        if mode == "API 风险": return [item for item in records if item.has_api_risk]
        if mode == "失败": return [item for item in records if item.error]
        return list(records)

    def _refresh_image_list(self) -> None:
        self._ensure_compatible_filter()
        current = self._current_record(); fingerprint = current.fingerprint if current else ""; self.image_list.clear()
        track = self._current_track()
        track_frames = {item.image_fingerprint: item for item in track.frames} if track else {}
        for record in self._visible_records():
            frame = track_frames.get(record.fingerprint)
            if frame and track and track.review_status not in {"accepted", "rejected"}:
                prefix = {"accepted": "确认", "rejected": "不可见", "needs_review": "异常", "unreviewed": "未审"}[frame.review_status]
                frame_text = "SAM2 框" if frame.box is not None else "SAM2 无框"
                label = f"[{prefix}] {Path(record.source_path).name}  · {frame_text}"
            else:
                prefix = {"approved": "通过", "rejected": "剔除", "unreviewed": "未审"}[record.review_status]
                label = f"[{prefix}] {Path(record.source_path).name}  · {len(record.detections)} 标签 / {len(record.candidate_detections)} 候选"
            item = QListWidgetItem(QIcon(record.source_path), label); item.setData(Qt.ItemDataRole.UserRole, record.fingerprint); item.setToolTip(record.source_path); self.image_list.addItem(item)
            if record.fingerprint == fingerprint: self.image_list.setCurrentItem(item)
        if self.image_list.currentRow() < 0 and self.image_list.count(): self.image_list.setCurrentRow(0)
        if self.project:
            self.export_summary.setText(f"图片 {len(self.project.images)} · 序列 {len(self.project.sequences)} · 轨迹 {len(self.project.tracks)} · 待审核轨迹 {sum(i.review_status in {'unreviewed', 'needs_review'} for i in self.project.tracks)} · 明确负样本 {sum(i.true_negative for i in self.project.images)}")
        self._refresh_workflow()

    def _current_record(self) -> ImageRecord | None:
        item = self.image_list.currentItem()
        if not item or not self.project: return None
        fingerprint = item.data(Qt.ItemDataRole.UserRole); return next((record for record in self.project.images if record.fingerprint == fingerprint), None)

    def _show_image(self, _row: int) -> None:
        record = self._current_record(); self.canvas.set_record(record, self.project.classes if self.project else []); self._refresh_class_combo()
        lines = []
        if record:
            status_text = {"approved": "已通过", "rejected": "已剔除", "unreviewed": "未审核"}.get(record.review_status, record.review_status)
            lines = [f"文件：{record.source_path}", f"尺寸：{record.width} × {record.height}", f"序列：{record.sequence_id or '-'}", f"状态：{status_text}", f"训练标签：{len(record.detections)}", f"切片候选：{len(record.candidate_detections)}", f"真实负样本：{'是' if record.true_negative else '否'}"]
            track = self._current_track()
            if track:
                frame = next((item for item in track.frames if item.image_fingerprint == record.fingerprint), None)
                if frame:
                    lines += [f"轨迹 mask 分数：{frame.mask_score:.3f}", f"CLIP 相似度：{frame.similarity if frame.similarity is not None else '-'}", f"质量标记：{', '.join(frame.quality_flags) or '正常'}"]
                    if track.review_status not in {"accepted", "rejected"}:
                        detection = None
                        if frame.box is not None:
                            detection = Detection(
                                track.class_id, *frame.box, frame.mask_score, frame.similarity,
                                "sam2_preview", False, track.track_id,
                            )
                        class_name = self.project.class_by_id.get(track.class_id).name if self.project and track.class_id in self.project.class_by_id else "目标"
                        flags = "、".join(QUALITY_FLAG_LABELS.get(item, item) for item in frame.quality_flags)
                        details = f"{class_name} {frame.mask_score:.2f}" + (f" · {flags}" if flags else " · SAM2")
                        self.canvas.set_track_overlay(detection, frame.review_status, details, track.track_id)
            if record.error: lines += ["", "错误：", record.error]
            if record.findings: lines += ["", "视觉 API 风险："] + [f"- [{item.severity}] {item.message}" for item in record.findings]
        self.findings_text.setPlainText("\n".join(lines))
        self._refresh_frame_review_actions()
        self._refresh_workflow()

    def _canvas_class_changed(self) -> None:
        self.canvas.active_class_id = str(self.class_combo.currentData() or "")

    def _canvas_selection_box_changed(self, box) -> None:
        enabled = box is not None
        for spin in (self.x_spin, self.y_spin, self.w_spin, self.h_spin): spin.setEnabled(enabled)
        self.apply_coordinates_btn.setEnabled(enabled)
        if not enabled:
            return
        x1, y1, x2, y2 = box
        for spin, value in zip((self.x_spin, self.y_spin, self.w_spin, self.h_spin), (x1, y1, x2 - x1, y2 - y1)):
            spin.blockSignals(True); spin.setValue(value); spin.blockSignals(False)
        if self.canvas.record:
            self.x_spin.setMaximum(max(0, self.canvas.record.width - 1)); self.y_spin.setMaximum(max(0, self.canvas.record.height - 1))
            self.w_spin.setMaximum(self.canvas.record.width); self.h_spin.setMaximum(self.canvas.record.height)

    def _apply_canvas_coordinates(self) -> None:
        self.canvas.apply_box_coordinates(self.x_spin.value(), self.y_spin.value(), self.w_spin.value(), self.h_spin.value())

    def _canvas_changed(self) -> None:
        if self.canvas.track_edit_mode:
            self._refresh_frame_review_actions(); self._refresh_workflow(); return
        if self.project and self.project_path: self.project.save(self.project_path)
        record = self._current_record()
        item = self.image_list.currentItem()
        if record and item:
            prefix = {"approved": "通过", "rejected": "剔除", "unreviewed": "未审"}[record.review_status]
            item.setText(f"[{prefix}] {Path(record.source_path).name}  · {len(record.detections)} 标签 / {len(record.candidate_detections)} 候选")
        self._refresh_workflow()

    def _set_review_status(self, status: str) -> None:
        record = self._current_record()
        if record:
            record.review_status = status
            if self.project and self.project_path: self.project.save(self.project_path)
            self._refresh_image_list()

    def _export_dataset(self, train_after: bool) -> None:
        try:
            if self.export_thread and self.export_thread.isRunning():
                QMessageBox.information(self, "正在导出", "数据集正在后台导出，可继续浏览页面或取消当前导出。")
                return
            project = self._ensure_project()
            scope = None
            if project.base_dataset_yaml:
                base_fingerprints = set(project.base_image_fingerprints)
                scope = tuple(item.fingerprint for item in project.images if item.fingerprint not in base_fingerprints)
            options = ExportOptions(
                include_augmentations=self.offline_aug_check.isChecked(), include_fingerprints=scope,
            )
            plan = build_export_plan(project, options)
            self._show_export_plan(plan)
            if plan.has_quality_risks:
                answer = QMessageBox.warning(
                    self, "数据集质量风险",
                    f"未处理异常/不确定图片 {plan.excluded_uncertain} 张、导出范围内未审核图片 {plan.unreviewed_images} 张、"
                    f"低置信度图片 {plan.low_confidence_images} 张、API 风险图片 {plan.api_risk_images} 张。\n"
                    f"目标不可见的 {plan.safe_excluded_target_not_visible} 张会安全排除。是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes: return
            snapshot = copy.deepcopy(project)
            self.export_service = DatasetExportService(options, None if project.base_dataset_yaml else self.history_registry)
            self.export_worker = ExportWorker(self.export_service, snapshot)
            self.export_thread = QThread(self); self.export_worker.moveToThread(self.export_thread)
            self.export_thread.started.connect(self.export_worker.run)
            self.export_worker.progress.connect(self._export_progress_changed)
            self.export_worker.finished.connect(self._export_finished)
            self.export_worker.cancelled.connect(self._export_cancelled)
            self.export_worker.failed.connect(self._export_failed)
            self.export_worker.finished.connect(self.export_thread.quit)
            self.export_worker.cancelled.connect(self.export_thread.quit)
            self.export_worker.failed.connect(self.export_thread.quit)
            self.export_thread.finished.connect(self.export_worker.deleteLater)
            self.export_thread.finished.connect(self._export_thread_finished)
            self.export_train_after = train_after
            self._set_export_running(True)
            self.export_progress.setRange(0, max(1, plan.estimated_original_images)); self.export_progress.setValue(0)
            self.export_progress_label.setText(f"已处理 0/{plan.estimated_original_images}")
            self.export_count_label.setText(f"预计输出 {plan.estimated_output_images} 张图片 / {plan.estimated_output_labels} 份标签")
            self.export_file_label.setText("正在准备导出…")
            self.export_thread.start()
        except Exception as exc: QMessageBox.warning(self, "导出失败", str(exc))

    def _refresh_export_summary(self, *_args) -> None:
        if not hasattr(self, "export_summary") or not self.project:
            return
        try:
            plan = build_export_plan(self.project, ExportOptions(include_augmentations=self.offline_aug_check.isChecked()))
            self._show_export_plan(plan)
        except Exception as exc:
            self.export_summary.setText(f"暂时无法导出：{exc}")

    def _show_export_plan(self, plan) -> None:
        self.export_summary.setText(
            f"将导出 {plan.estimated_original_images} 张有效图片  ·  "
            f"目标不可见，安全排除 {plan.safe_excluded_target_not_visible} 张  ·  "
            f"未处理异常 {plan.excluded_uncertain} 张\n"
            f"预计输出 {plan.estimated_output_images} 张图片 / {plan.estimated_output_labels} 份 YOLO 标签"
        )

    def _set_export_running(self, running: bool) -> None:
        self.export_btn.setEnabled(not running); self.export_train_btn.setEnabled(not running)
        self.offline_aug_check.setEnabled(not running)
        self.export_progress.setVisible(running); self.export_cancel_btn.setVisible(running)
        self.export_cancel_btn.setEnabled(running)

    def _export_progress_changed(self, value: ExportProgress) -> None:
        self.export_progress.setRange(0, max(1, value.total_images)); self.export_progress.setValue(value.processed_images)
        self.export_progress_label.setText(f"已处理 {value.processed_images}/{value.total_images}")
        self.export_file_label.setText(f"{value.stage}：{value.current_file}" if value.current_file else value.stage)
        self.export_count_label.setText(f"已写 {value.outputs_written}，预计输出 {value.estimated_outputs} 张图片")

    def _export_finished(self, result: ExportResult) -> None:
        self.last_export_result = result
        self.export_result.setPlainText(
            f"数据集已生成：\n{result.output_dir}\n\ndata.yaml：\n{result.data_yaml}\n\n统计报告：\n{result.report_path}\n\n"
            f"导出原图：{result.plan.estimated_original_images} 张\n安全排除目标不可见：{result.plan.safe_excluded_target_not_visible} 张"
        )
        self.open_export_btn.setVisible(True); self.open_report_btn.setVisible(True)
        self.tabs.setCurrentIndex(2)
        if self.project and self.project.base_dataset_yaml:
            self.export_result.appendPlainText("\n正在与基础数据集合并为增量版本...")
            self.incrementalMergeRequested.emit(
                self.project.base_dataset_yaml, str(result.data_yaml), self.project.base_dataset_record_id,
            )
            return
        self.datasetReady.emit(str(result.data_yaml))
        if self.export_train_after: self.trainRequested.emit(str(result.data_yaml))

    def _export_cancelled(self, message: str) -> None:
        self.export_result.setPlainText(f"{message}\n未完成目录已安全清理。")

    def _export_failed(self, message: str) -> None:
        self.export_result.setPlainText(f"导出失败：{message}\n未完成目录已尝试安全清理。")
        QMessageBox.warning(self, "导出失败", message)

    def _export_thread_finished(self) -> None:
        self._set_export_running(False)
        if self.export_thread: self.export_thread.deleteLater()
        self.export_thread = None; self.export_worker = None; self.export_service = None
        self._refresh_incomplete_export_button()

    def _cancel_export(self) -> None:
        if self.export_service:
            self.export_service.cancel(); self.export_cancel_btn.setEnabled(False)
            self.export_file_label.setText("正在安全取消并清理未完成目录…")

    def _open_export_directory(self) -> None:
        if self.last_export_result and self.last_export_result.output_dir.is_dir():
            os.startfile(self.last_export_result.output_dir)  # type: ignore[attr-defined]

    def _open_export_report(self) -> None:
        if self.last_export_result and self.last_export_result.report_path.is_file():
            os.startfile(self.last_export_result.report_path)  # type: ignore[attr-defined]

    def _refresh_incomplete_export_button(self) -> None:
        if not hasattr(self, "cleanup_exports_btn"): return
        root = Path(self.project.output_root) if self.project else Path(self.settings.output_dir) / "datasets"
        count = len(find_incomplete_exports(root)) + len(find_legacy_incomplete_exports(root))
        self.cleanup_exports_btn.setVisible(bool(count)); self.cleanup_exports_btn.setText(f"清理未完成导出（{count}）")

    def _cleanup_incomplete_exports(self) -> None:
        root = Path(self.project.output_root) if self.project else Path(self.settings.output_dir) / "datasets"
        paths = find_incomplete_exports(root)
        legacy_paths = find_legacy_incomplete_exports(root)
        if not paths and not legacy_paths: self._refresh_incomplete_export_button(); return
        answer = QMessageBox.question(
            self, "清理未完成导出",
            f"将删除 {len(paths)} 个带标记目录和 {len(legacy_paths)} 个缺少 data.yaml 的旧版残留目录。"
            "\n源图片和已完成数据集不会受影响。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes: return
        errors = []
        for path in paths:
            try: cleanup_incomplete_export(path, root)
            except Exception as exc: errors.append(f"{path.name}: {exc}")
        for path in legacy_paths:
            try: cleanup_legacy_incomplete_export(path, root)
            except Exception as exc: errors.append(f"{path.name}: {exc}")
        self._refresh_incomplete_export_button()
        if errors: QMessageBox.warning(self, "部分目录未清理", "\n".join(errors))

    def apply_settings_to_model(self, save: bool = False) -> None:
        if hasattr(self, "offline_aug_check"):
            self.settings.offline_augmentation_default = self.offline_aug_check.isChecked()
        self.settings.vision_api_enabled = self.api_enabled.isChecked()
        self.settings.vision_api_base_url = self.api_base_edit.text().strip()
        self.settings.vision_api_model = self.api_model_edit.text().strip()
        cache = self.cache_edit.text().strip() or self.settings.annotation_cache_dir
        self.settings.annotation_cache_dir = str(self.storage_policy.assert_write_path(cache, "自动标注模型缓存"))
        self.settings.annotation_hf_endpoint = self.hf_endpoint_edit.text().strip()
        self.settings.annotation_grounding_model = self.grounding_model_edit.text().strip() or self.settings.annotation_grounding_model
        self.settings.annotation_clip_model = self.clip_model_edit.text().strip() or self.settings.annotation_clip_model
        self.settings.annotation_sam2_model = self.sam2_model_edit.text().strip() or self.settings.annotation_sam2_model
        self.settings.annotation_box_threshold = self.box_threshold_spin.value()
        self.settings.annotation_text_threshold = self.text_threshold_spin.value()
        self.settings.annotation_nms_iou = self.nms_threshold_spin.value()
        self.settings.annotation_similarity_threshold = self.similarity_threshold_spin.value()
        if save:
            save_settings(self.settings, self.settings_path)

    def persist_settings(self) -> None:
        self.apply_settings_to_model(save=True)
