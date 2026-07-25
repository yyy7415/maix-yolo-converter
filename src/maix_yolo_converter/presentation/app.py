from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path

from PySide6.QtCore import QProcess, QSize, QThread, QTimer, Qt
from PySide6.QtGui import QColor, QCloseEvent, QIcon, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..analysis_dependencies import analysis_install_args, check_analysis_dependencies
from ..compatibility import model_type_selection_errors, validate_onnx_conversion
from ..config import AppSettings, DEFAULT_MAIXCAM2_DOCKER_TEMPLATE, DEFAULT_MAIXCAM2_TEMPLATE, DEFAULT_MAIXCAM_DOCKER_TEMPLATE, DEFAULT_MAIXCAM_TEMPLATE, DEFAULT_PT_EXPORT_ULTRALYTICS, DEFAULT_PT_EXPORT_YOLOV5, DEFAULT_TRAIN_ULTRALYTICS, DEFAULT_TRAIN_YOLOV5, SUPPORTED_YOLO_TYPES, load_runtime_settings, save_settings
from ..env_utils import list_conda_envs, test_python_environment
from ..environment_probe import environment_ready_for
from ..mud import parse_labels
from ..history import HistoryRecord, HistoryRegistry
from ..guides import GUIDE_CONTENT_VERSION, GuideProgress, GuideRegistry
from ..netron_utils import build_netron_launch_plan, launch_netron
from ..onnx_utils import NodeInfo, OnnxInfo, filter_nodes, infer_input_hw
from ..pt_utils import PtInfo
from ..pt_inspection import PtInspectionService
from ..recommender import RecommendationResult, recommend_outputs
from ..pretrained_models import PretrainedModelManager
from ..storage import ProjectStorageLayout, StoragePolicy, StoragePolicyError, StorageUsageSummary, configure_runtime_environment
from ..storage_cleanup import StorageCleanupService
from ..dataset_merge import DatasetMergeService
from ..templates import render_template
from ..training import TrainingContinuation, TrainingRequest, TrainingResult, TrainingService, build_training_continuation, inspect_training_run_epochs, preflight_training_result, render_training_command, training_repair_args
from ..training_analysis import count_training_images, initial_epoch_recommendation, snapshot_training_run
from ..workflow import ConversionRequest, ConverterService, assert_safe_docker_workdir, build_variables, create_output_dir, model_names, preflight_conversion, preview_docker_sync_commands
from ..workspace_manager import WorkspaceManager
from ..yolo_infer import infer_yolo_type_from_onnx, infer_yolo_type_from_onnx_with_reason
from .pages import AnnotationPage, GuidePage, HistoryPage, HomePage, NodesPage, OutputPage, TrainingAnalysisPage
from .guidance import GuidanceController
from .search import FeatureSearchDialog
from .dataset_merge_dialog import DatasetMergeDialog
from .state import LEGACY_PAGE_ORDER, PAGE_BY_ID, PAGE_DESCRIPTORS, FeatureEntry, PageId
from .storage_cleanup_dialog import StorageCleanupDialog, format_bytes
from .setup_wizard import EnvironmentSetupDialog
from .notifications import DialogPresenter
from .environment_state import EnvironmentStateStore
from .theme import theme_tokens
from .widgets import CollapsibleContextPanel, DropLineEdit, NextActionBanner, WrappedLabelController, icon
from .workers import ConvertWorker, ModelPrepareWorker, ParseWorker, StorageCleanupScanWorker, StorageCleanupWorker, StorageSummaryWorker, TrainWorker


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        project_root = Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or Path.cwd()).resolve()
        self.project_root = project_root
        configure_runtime_environment(ProjectStorageLayout.from_project(project_root))
        self.settings, self.settings_path = load_runtime_settings(project_root)
        self.storage_layout = configure_runtime_environment(
            ProjectStorageLayout.from_project(project_root, self.settings.data_root)
        )
        self.storage_policy = StoragePolicy(self.storage_layout.root)
        history_roots = [Path(self.settings.output_dir), self.storage_layout.yolo_models, self.settings_path.parent / "outputs"]
        self.history_registry = HistoryRegistry(self.storage_layout.history_index, roots=history_roots)
        self.service = ConverterService(self.settings, history_registry=self.history_registry)
        self.training_service = TrainingService(self.settings, history_registry=self.history_registry)
        self.pretrained_manager = PretrainedModelManager(self.settings)
        self.thread: QThread | None = None
        self.worker: ConvertWorker | None = None
        self.train_thread: QThread | None = None
        self.train_worker: TrainWorker | None = None
        self.model_thread: QThread | None = None
        self.model_worker: ModelPrepareWorker | None = None
        self.last_training_best: Path | None = None
        self.last_training_run: Path | None = None
        self.last_training_yolo_type = ""
        self.pending_continuation: TrainingContinuation | None = None
        self.training_cancel_requested = False
        self.training_repair_action = ""
        self.training_dependency_process: QProcess | None = None
        self.parse_thread: QThread | None = None
        self.parse_worker: ParseWorker | None = None
        self.cleanup_thread: QThread | None = None
        self.cleanup_worker: StorageCleanupScanWorker | StorageCleanupWorker | None = None
        self.cleanup_dialog: StorageCleanupDialog | None = None
        self.cleanup_service = StorageCleanupService(self.storage_layout)
        self.dataset_merge_dialog: DatasetMergeDialog | None = None
        self.current_onnx_info: OnnxInfo | None = None
        self.current_pt_info: PtInfo | None = None
        self.netron_process: subprocess.Popen[str] | None = None
        self.netron_url = ""
        self.netron_model: Path | None = None
        self.visible_nodes: list[NodeInfo] = []
        self.current_recommendation: RecommendationResult | None = None
        self.output_names_source = "auto"
        self.action_buttons: list[QPushButton] = []
        self.guide_registry = GuideRegistry()
        self._onboarding_scheduled = False
        self.current_page = PageId.HOME
        self.page_widgets: dict[PageId, QWidget] = {}
        self.page_indices: dict[PageId, int] = {}
        self._close_when_idle = False
        self.environment_dialog: EnvironmentSetupDialog | None = None
        self.environment_snapshot = None
        self.environment_canonical_snapshot = None
        self.environment_state = EnvironmentStateStore(self.storage_layout, self.settings, self.settings_path, self)
        self.environment_state.snapshotChanged.connect(self._canonical_environment_updated)
        self.environment_state.probeFailed.connect(self._environment_probe_failed)
        self.environment_state.deepProbeFinished.connect(self._deep_environment_finished)
        self.environment_state.deepProbeFailed.connect(self._deep_environment_failed)
        if self.environment_state.snapshot is not None:
            self._canonical_environment_updated(self.environment_state.snapshot)
        self.dialog_presenter = DialogPresenter(self)
        self.setWindowTitle("MaixCAM / MaixCAM2 YOLO 模型转换工作台")
        self.setMinimumSize(1100, 700)
        self.resize(1600, 900)
        self._build_ui()
        self._register_guidance_anchors()
        self.guidance = GuidanceController(
            self, self.guide_registry, self.settings.guide_progress,
            self._save_guide_progress, self._navigate_guide_page, self._resolve_guidance_anchor,
        )
        self.guidance.progressChanged.connect(self.guide_page.update_progress)
        self.feature_search = FeatureSearchDialog(self)
        self.feature_search.featureSelected.connect(self._open_feature)
        self.search_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self.search_shortcut.activated.connect(self._open_feature_search)
        self._apply_design_system()
        self._load_settings_into_ui()
        self._refresh_conversion_next_action()
        self._refresh_training_next_action()
        self._refresh_toolchain_gate()
        if self.settings.prepared_devices:
            self.home_page.update_environment("已记录：" + "、".join(self.settings.prepared_devices), self.settings.environment_setup_completed)
        self.wrapped_label_controller = WrappedLabelController(self)
        QTimer.singleShot(0, self.wrapped_label_controller.refresh_all)
        QTimer.singleShot(0, self._refresh_analysis_dependencies)
        # Fresh installs probe inside the environment wizard. Existing
        # installations refresh through the same store when the user opens the
        # wizard or requests a recheck, keeping startup non-blocking.
        self._switch_workspace_page(PageId.HOME)
        self.statusBar().showMessage("就绪")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._onboarding_scheduled:
            self._onboarding_scheduled = True
            QTimer.singleShot(100, self._maybe_start_onboarding)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(1100, 700)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F1:
            self._open_guide_page()
            event.accept()
            return
        super().keyPressEvent(event)

    def _has_running_tasks(self) -> bool:
        threads = (self.thread, self.train_thread, self.model_thread, self.parse_thread, self.cleanup_thread)
        if any(item and item.isRunning() for item in threads): return True
        if self.dataset_merge_dialog and self.dataset_merge_dialog.thread and self.dataset_merge_dialog.thread.isRunning():
            return True
        if self.environment_dialog and self.environment_dialog.is_busy:
            return True
        if self.environment_state.busy:
            return True
        if hasattr(self, "annotation_page"):
            return bool(
                (self.annotation_page.task_thread and self.annotation_page.task_thread.isRunning())
                or (self.annotation_page.export_thread and self.annotation_page.export_thread.isRunning())
                or (self.annotation_page.capability_thread and self.annotation_page.capability_thread.isRunning())
            )
        return False

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._has_running_tasks():
            if hasattr(self, "search_shortcut"):
                self.search_shortcut.setEnabled(False)
            self.environment_state.close()
            event.accept(); return
        if not self._close_when_idle:
            answer = QMessageBox.question(
                self, "任务仍在运行", "导出、训练或转换任务仍在运行。\n取消任务并在安全清理后退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore(); return
            self._close_when_idle = True
            self.service.cancel(); self.training_service.cancel(); self.pretrained_manager.cancel()
            if self.cleanup_worker is not None:
                self.cleanup_worker.cancel()
            if self.dataset_merge_dialog and self.dataset_merge_dialog.worker:
                self.dataset_merge_dialog.worker.cancel()
            if self.environment_dialog and self.environment_dialog.is_busy:
                self.environment_dialog._cancel_or_close()
            self.environment_state.cancel()
            if hasattr(self, "annotation_page"):
                self.annotation_page._cancel_export(); self.annotation_page._cancel_task()
        event.ignore(); QTimer.singleShot(250, self._close_if_idle)

    def _close_if_idle(self) -> None:
        if self._has_running_tasks(): QTimer.singleShot(250, self._close_if_idle)
        else: self.close()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("AppRoot")
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

        root_layout.addWidget(self._build_nav_panel())

        center = QFrame()
        center.setObjectName("CenterShell")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self._build_top_bar())

        self.workspace = QStackedWidget()
        self.workspace.setObjectName("Workspace")
        self.home_page = HomePage()
        self.home_page.pageRequested.connect(self._switch_workspace_page)
        self.home_page.guideRequested.connect(self._start_guide)
        self.home_page.environmentSetupRequested.connect(self._open_environment_setup)
        page_factories = (
            (PageId.HOME, lambda: self.home_page),
            (PageId.CONVERT, self._build_convert_page),
            (PageId.NODES, self._build_nodes_tab),
            (PageId.ANNOTATION, self._build_annotation_tab),
            (PageId.HISTORY, self._build_history_tab),
            (PageId.TRAINING, self._build_training_tab),
            (PageId.SETTINGS, self._build_template_tab),
            (PageId.PREVIEW, self._build_command_tab),
            (PageId.LOGS, self._build_log_tab),
            (PageId.GUIDE, self._build_guide_tab),
        )
        for page_id, factory in page_factories:
            widget = factory()
            self.page_widgets[page_id] = widget
            self.page_indices[page_id] = self.workspace.addWidget(widget)
        center_layout.addWidget(self.workspace, 1)
        root_layout.addWidget(center, 1)

        self.context_panel = CollapsibleContextPanel(self._build_info_panel())
        root_layout.addWidget(self.context_panel)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())

    def _build_top_bar(self) -> QWidget:
        top = QFrame()
        top.setObjectName("TopBar")
        layout = QHBoxLayout(top)
        layout.setContentsMargins(22, 16, 22, 16)
        layout.setSpacing(14)

        self.workspace_label = QLabel("MAIX YOLO · DEPLOYMENT WORKSPACE")
        self.workspace_label.setObjectName("WorkspaceLabel")
        self.workspace_label.setWordWrap(True)
        self.workspace_label.setToolTip("MAIX YOLO · DEPLOYMENT WORKSPACE")
        self.workspace_label.setAccessibleName("Maix YOLO 模型部署工作区")
        layout.addWidget(self.workspace_label, 1)

        self.search_button = QPushButton("查找功能   Ctrl+K")
        self.search_button.setObjectName("SearchButton")
        self.search_button.setIcon(icon("search"))
        self.search_button.setAccessibleName("查找功能，快捷键 Ctrl+K")
        self.search_button.setToolTip("查找功能（Ctrl+K）")
        self.search_button.clicked.connect(self._open_feature_search)
        layout.addWidget(self.search_button)

        self.help_button = QPushButton("使用指南  F1")
        self.help_button.setObjectName("HelpButton")
        self.help_button.setAccessibleName("打开使用指南，快捷键 F1")
        self.help_button.clicked.connect(self._open_guide_page)
        layout.addWidget(self.help_button)

        self.top_device_chip = QLabel("设备：-")
        self.top_yolo_chip = QLabel("YOLO：-")
        self.top_backend_chip = QLabel("后端：auto")
        for chip in [self.top_device_chip, self.top_yolo_chip, self.top_backend_chip]:
            chip.setObjectName("TopChip")
            layout.addWidget(chip)
        return top

    def _build_nav_panel(self) -> QWidget:
        nav = QFrame()
        self.nav_panel = nav
        nav.setObjectName("NavPanel")
        nav.setFixedWidth(218)
        layout = QVBoxLayout(nav)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(12)

        self.nav_title = QLabel("Maix YOLO")
        self.nav_title.setObjectName("NavTitle")
        self.nav_title.setWordWrap(True)
        self.nav_title.setToolTip("Maix YOLO")
        self.nav_subtitle = QLabel("CONVERSION CONSOLE")
        self.nav_subtitle.setObjectName("NavSubtitle")
        self.nav_subtitle.setWordWrap(True)
        self.nav_subtitle.setToolTip("CONVERSION CONSOLE")
        brand = QFrame()
        brand.setObjectName("BrandCard")
        brand_layout = QVBoxLayout(brand)
        brand_layout.setContentsMargins(14, 14, 14, 14)
        brand_layout.setSpacing(4)
        brand_layout.addWidget(self.nav_title)
        brand_layout.addWidget(self.nav_subtitle)
        layout.addWidget(brand)

        self.nav_scroll = QScrollArea()
        self.nav_scroll.setObjectName("NavScroll")
        self.nav_scroll.setWidgetResizable(True)
        self.nav_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nav_content = QWidget()
        nav_content.setObjectName("NavScrollContent")
        nav_content.setMinimumWidth(0)
        nav_content.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        nav_content_layout = QVBoxLayout(nav_content)
        nav_content_layout.setContentsMargins(0, 0, 0, 0)
        nav_content_layout.setSpacing(12)

        self.nav_buttons: list[QPushButton] = []
        self.nav_buttons_by_page: dict[PageId, QPushButton] = {}
        groups: dict[str, list] = {}
        for descriptor in PAGE_DESCRIPTORS:
            groups.setdefault(descriptor.group, []).append(descriptor)
        for group_name, descriptors in groups.items():
            nav_label = QLabel(group_name)
            nav_label.setObjectName("NavSectionLabel")
            nav_content_layout.addWidget(nav_label)
            nav_box = QFrame()
            nav_box.setObjectName("NavButtonGroup")
            nav_layout = QVBoxLayout(nav_box)
            nav_layout.setContentsMargins(6, 6, 6, 6)
            nav_layout.setSpacing(5)
            for descriptor in descriptors:
                btn = self._build_nav_button(descriptor)
                self.nav_buttons.append(btn)
                self.nav_buttons_by_page[descriptor.page_id] = btn
                nav_layout.addWidget(btn)
            nav_content_layout.addWidget(nav_box)
        nav_content_layout.addStretch(1)
        self.nav_scroll.setWidget(nav_content)
        layout.addWidget(self.nav_scroll, 1)

        theme_label = QLabel("界面主题")
        theme_label.setObjectName("NavSectionLabel")
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("深夜模式", "night")
        self.theme_combo.addItem("白天模式", "day")
        self.theme_combo.setToolTip("切换整体配色。深夜模式适合低光环境，白天模式适合明亮环境。")
        self.theme_combo.currentIndexChanged.connect(lambda _=0: self._set_theme_mode(self.theme_combo.currentData()))
        layout.addWidget(theme_label)
        layout.addWidget(self.theme_combo)

        self.toast_label = QLabel("就绪")
        self.toast_label.setObjectName("Toast")
        self.toast_label.setVisible(False)
        self.toast_label.setWordWrap(True)
        layout.addWidget(self.toast_label)

        return nav

    def _build_nav_button(self, descriptor) -> QPushButton:
        btn = QPushButton(descriptor.title)
        btn.setObjectName("NavButton")
        btn.setIcon(icon(descriptor.icon))
        btn.setCheckable(True)
        btn.setMinimumHeight(44)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(descriptor.subtitle)
        btn.setAccessibleName(f"打开{descriptor.title}")
        btn.setProperty("fullTitle", descriptor.title)
        btn.setProperty("compactTitle", descriptor.compact_title)
        btn.clicked.connect(lambda _=False, page_id=descriptor.page_id: self._switch_workspace_page(page_id))
        return btn

    def _normalize_page_id(self, page: PageId | int | str) -> PageId:
        if isinstance(page, PageId):
            return page
        if isinstance(page, int):
            return LEGACY_PAGE_ORDER[page]
        return PageId(page)

    def _switch_workspace_page(self, page: PageId | int | str) -> None:
        page_id = self._normalize_page_id(page)
        self.current_page = page_id
        if hasattr(self, "workspace") and page_id in self.page_indices:
            self.workspace.setCurrentIndex(self.page_indices[page_id])
        for button_page, btn in getattr(self, "nav_buttons_by_page", {}).items():
            btn.setChecked(button_page == page_id)
        descriptor = PAGE_BY_ID[page_id]
        if page_id == PageId.HISTORY and hasattr(self, "history_page"):
            self.history_page.refresh()
        if page_id == PageId.HOME and hasattr(self, "home_page"):
            self.home_page.update_recent(self.history_registry.scan())
        if hasattr(self, "context_page_title"):
            self.context_page_title.setText(descriptor.title)
            self.context_page_description.setText(descriptor.subtitle)

    def _open_feature_search(self) -> None:
        self.feature_search.open_search()

    def _open_feature(self, entry: FeatureEntry) -> None:
        if entry.guide_id:
            self._open_guide_page(entry.guide_id)
            return
        self._switch_workspace_page(entry.page_id)
        if entry.focus_target:
            widget = getattr(self, entry.focus_target, None)
            if widget is not None:
                widget.setFocus()
                self._flash_widget(widget)

    def _build_guide_tab(self) -> QWidget:
        self.guide_page = GuidePage(self.guide_registry, self.settings.guide_progress)
        self.guide_search_edit = self.guide_page.search_edit
        self.guide_page.guideRequested.connect(self._start_guide)
        self.guide_page.navigateRequested.connect(self._navigate_and_highlight)
        return self.guide_page

    def _register_guidance_anchors(self) -> None:
        anchors = {
            "model_path_edit": "conversion_model",
            "calib_dir_edit": "conversion_calibration",
            "start_btn": "conversion_start",
            "train_data_edit": "training_dataset",
            "train_model_edit": "training_model",
            "train_start_btn": "training_start",
            "use_best_btn": "training_best_convert",
            "python_executable_edit": "python_executable_edit",
            "maixcam_backend_combo": "maixcam_backend_combo",
            "data_root_edit": "data_root_edit",
            "cleanup_cache_btn": "cleanup_cache_btn",
            "environment_setup_btn": "environment_setup_button",
            "toolchain_gate": "conversion_toolchain_gate",
            "log_text": "log_text",
        }
        for attribute, anchor in anchors.items():
            widget = getattr(self, attribute, None)
            if isinstance(widget, QWidget):
                widget.setObjectName(anchor); widget.setProperty("guideAnchor", anchor)

    def _navigate_guide_page(self, page_id: str) -> None:
        page = PageId(page_id)
        self._switch_workspace_page(page)
        if page == PageId.TRAINING and hasattr(self, "training_workspace_tabs"):
            self.training_workspace_tabs.setCurrentIndex(0)

    def _prepare_guide_anchor(self, page_id: str, anchor: str) -> None:
        if page_id == PageId.ANNOTATION.value and hasattr(self, "annotation_page"):
            if anchor in {"annotation_source"}:
                self.annotation_page.tabs.setCurrentIndex(0)
            elif anchor == "annotation_export":
                self.annotation_page.tabs.setCurrentIndex(2)
            else:
                self.annotation_page.tabs.setCurrentIndex(1)
        elif page_id == PageId.TRAINING.value and hasattr(self, "training_workspace_tabs"):
            self.training_workspace_tabs.setCurrentIndex(0)

    def _resolve_guidance_anchor(self, page_id: str, anchor: str) -> QWidget | None:
        self._prepare_guide_anchor(page_id, anchor)
        try:
            page = self.page_widgets[PageId(page_id)]
        except (KeyError, ValueError):
            return None
        if page.objectName() == anchor or page.property("guideAnchor") == anchor:
            return page
        for widget in page.findChildren(QWidget):
            if widget.objectName() == anchor or widget.property("guideAnchor") == anchor:
                return widget
        return None

    def _navigate_and_highlight(self, page_id: str, anchor: str) -> None:
        self._navigate_guide_page(page_id)
        QTimer.singleShot(30, lambda: self._focus_guide_anchor(page_id, anchor))

    def _focus_guide_anchor(self, page_id: str, anchor: str) -> None:
        widget = self._resolve_guidance_anchor(page_id, anchor)
        if widget is None:
            self._show_toast("已打开相关页面；当前版本未找到对应控件", tone="warning")
            return
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self._flash_widget(widget)

    def _save_guide_progress(self, progress: GuideProgress) -> None:
        self.settings.guide_progress[progress.guide_id] = progress.to_dict()
        self.settings.guide_content_version = GUIDE_CONTENT_VERSION
        if progress.guide_id == "quick_start" and progress.completed:
            self.settings.onboarding_completed = True
        save_settings(self.settings, self.settings_path)
        if hasattr(self, "guide_page"):
            self.guide_page.progress_values = self.settings.guide_progress

    def _start_guide(self, guide_id: str) -> None:
        self.guidance.start(guide_id)

    def _open_guide_page(self, guide_id: str = "") -> None:
        self._switch_workspace_page(PageId.GUIDE)
        if guide_id:
            self.guide_page.show_guide(guide_id)
        self.guide_page.search_edit.setFocus()

    def _maybe_start_onboarding(self) -> None:
        if os.environ.get("MAIX_DISABLE_ONBOARDING", "").strip() == "1":
            return
        if not self.settings.environment_setup_completed:
            self._open_environment_setup()
            return
        if self.isVisible() and not self.settings.onboarding_completed and not self._has_running_tasks():
            self.guidance.start("quick_start")

    def _open_environment_setup(self) -> None:
        if self.environment_dialog is not None and self.environment_dialog.isVisible():
            self.environment_dialog.raise_(); self.environment_dialog.activateWindow(); return
        self.environment_dialog = EnvironmentSetupDialog(
            self.storage_layout, self.settings, self.settings_path, self, self.dialog_presenter,
        )
        self.environment_dialog.setupCompleted.connect(self._environment_setup_completed)
        self.environment_dialog.probeCompleted.connect(self._environment_probe_updated)
        self.environment_dialog.finished.connect(self._environment_dialog_closed)
        self.environment_dialog.open()
        self.environment_dialog.show()
        self.environment_dialog.raise_()
        self.environment_dialog.activateWindow()
        QTimer.singleShot(0, self._refocus_environment_dialog)

    def _environment_probe_updated(self, snapshot) -> None:
        self.environment_state.publish(snapshot)

    def _canonical_environment_updated(self, snapshot) -> None:
        self.environment_canonical_snapshot = snapshot
        self.environment_snapshot = self.environment_state.legacy_snapshot
        self._refresh_toolchain_gate()
        devices = tuple(self.settings.prepared_devices)
        ready = bool(devices) and bool(self.environment_snapshot) and environment_ready_for(self.environment_snapshot, devices)
        detail = "环境已就绪：" + "、".join(devices) if ready else "环境检测完成，存在可选或待处理项"
        if hasattr(self, "home_page"):
            deep_label = {
                "available": "深度检测已完成",
                "denied": "深度检测 UAC 已取消",
                "failed": "深度检测失败",
                "stale": "深度检测结果已过期",
            }.get(snapshot.deep_probe_status, "深度检测未执行")
            self.home_page.update_environment(f"{detail} · {deep_label}", ready)
        if hasattr(self, "deep_probe_status_label"):
            when = str(snapshot.deep_probe.get("completed_at") or self.settings.deep_probe_last_at or "")
            suffix = f" · {when[:19].replace('T', ' ')}" if when else ""
            labels = {
                "available": "深度检测：已完成",
                "denied": "深度检测：UAC 已取消",
                "failed": "深度检测：失败",
                "stale": "深度检测：结果已过期",
                "running": "深度检测：等待管理员授权",
            }
            self.deep_probe_status_label.setText(labels.get(snapshot.deep_probe_status, "深度检测：未执行") + suffix)

    def _refresh_environment_state(self) -> None:
        self.environment_state.refresh()

    def _environment_probe_failed(self, message: str) -> None:
        self.dialog_presenter.present(
            "canonical-environment-probe-failed", "环境检测失败", message,
            level="critical", action_text="重新检测", on_action=self._refresh_environment_state,
            is_stale=lambda: not self.isVisible(),
        )

    def _start_deep_environment_probe(self) -> None:
        if self.environment_state.busy:
            self._show_toast("环境检测任务正在运行，请稍候")
            return
        answer = QMessageBox.question(
            self,
            "深度只读环境检测",
            "接下来会弹出一次 Windows UAC，用于只读检查 Docker Desktop 服务、Docker Engine、"
            "WSL2、Hyper-V、GPU、磁盘和容器挂载。\n\n"
            "不会拉取镜像、安装软件、删除容器或修改系统配置。\n"
            "若已有已采用的停止容器，普通工具链检测可能自动启动它；若只有本地兼容镜像，"
            "会创建并启动应用专用容器。\n\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.isMinimized():
            self.showNormal()
        self.raise_(); self.activateWindow()
        self.deep_probe_status_label.setText("深度检测：等待管理员授权")
        self.deep_probe_btn.setEnabled(False)
        QTimer.singleShot(0, self.environment_state.refresh_deep)

    def _deep_environment_finished(self, snapshot) -> None:
        if hasattr(self, "deep_probe_btn"):
            self.deep_probe_btn.setEnabled(True)
        if snapshot.deep_probe_status == "available":
            self._show_toast("深度系统与 Docker 检测完成", tone="success")
        elif snapshot.deep_probe_status == "denied":
            self.dialog_presenter.present(
                "deep-probe-denied", "深度检测未执行",
                "管理员授权已取消。普通环境检测结果仍然有效。",
                level="warning", is_stale=lambda: snapshot is not self.environment_state.snapshot,
            )
        elif snapshot.deep_probe_status == "failed":
            self.dialog_presenter.present(
                "deep-probe-result-failed", "深度检测失败",
                str(snapshot.deep_probe.get("error") or "管理员助手未返回有效结果。普通检测结果仍然有效。"),
                level="critical", action_text="重新检测", on_action=self._start_deep_environment_probe,
                is_stale=lambda: snapshot is not self.environment_state.snapshot,
            )

    def _deep_environment_failed(self, message: str) -> None:
        if hasattr(self, "deep_probe_btn"):
            self.deep_probe_btn.setEnabled(True)
        if hasattr(self, "deep_probe_status_label"):
            self.deep_probe_status_label.setText("深度检测：失败")
        self.dialog_presenter.present(
            "deep-probe-failed", "深度检测失败", message,
            level="critical", action_text="重新检测", on_action=self._start_deep_environment_probe,
            is_stale=lambda: not self.isVisible(),
        )

    def _refocus_environment_dialog(self) -> None:
        dialog = self.environment_dialog
        if dialog is None or not dialog.isVisible():
            return
        dialog.raise_()
        dialog.activateWindow()
        dialog.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def _environment_setup_completed(self, _result) -> None:
        self._refresh_environment_state()
        self._show_toast("工具链操作完成，正在刷新统一环境状态", tone="success")

    def _environment_dialog_closed(self, _code: int) -> None:
        self.dialog_presenter.cancel_prefix("toolchain-candidate:")
        self.dialog_presenter.cancel("environment-worker-failed")
        self.dialog_presenter.cancel("toolchain-setup-failed")
        dialog = self.environment_dialog
        self.environment_dialog = None
        if dialog is not None:
            dialog.deleteLater()
        self._refresh_toolchain_gate()
        if self.settings.environment_setup_completed and not self.settings.onboarding_completed:
            QTimer.singleShot(100, self._maybe_start_onboarding)

    def _annotation_capabilities_changed(self, snapshot) -> None:
        if not hasattr(self, "annotation_capability_settings_label"):
            return
        ready = sum(item.usable for item in snapshot.capabilities.values())
        verified = sum(item.state == "verified" for item in snapshot.capabilities.values())
        verified_times = [item.verified_at for item in snapshot.capabilities.values() if item.verified_at]
        latest = max(verified_times) if verified_times else "尚未执行"
        latest_display = latest[:19].replace("T", " ") if latest != "尚未执行" else latest
        self.annotation_capability_settings_label.setText(
            f"自动标注能力：{ready}/{len(snapshot.capabilities)} 可用，{verified} 项已深度验证 · 最近：{latest_display}"
        )
        self.annotation_capability_settings_label.setToolTip(
            f"训练/SAM2 Python：{snapshot.python_executable or '未配置'}\n"
            f"最近验证报告：{snapshot.report_path}"
        )

    def _recheck_annotation_capabilities(self) -> None:
        self.annotation_capability_settings_label.setText("自动标注能力：正在快速重新检测")
        self.annotation_page._refresh_capabilities()
        self._show_toast("正在后台检查自动标注依赖与本地模型文件；不会加载模型或联网")

    def _refresh_toolchain_gate(self, *_args) -> None:
        if not hasattr(self, "toolchain_gate") or not hasattr(self, "device_combo"):
            return
        device = self.device_combo.currentText()
        status = self.environment_snapshot.toolchains.get(device) if self.environment_snapshot else None
        ready = device in self.settings.prepared_devices and (status is None or status.ready)
        if ready:
            version = (status.version if status else "") or self.settings.toolchain_versions.get(device, "已验证")
            self.toolchain_gate.set_action(
                f"{device} 工具链已就绪", version, "重新检查环境", "troubleshooting",
            )
        elif status and status.state == "compatible":
            self.toolchain_gate.set_action(
                f"发现兼容的 {device} 工具链",
                f"{status.version or '版本未知'} · {status.container} · 待采用",
                "检查并采用", "troubleshooting",
            )
        elif status and status.state == "first_conversion":
            self.toolchain_gate.set_action(
                f"{device} 工具链接口兼容",
                f"{status.version or '版本未知'} · 首次转换时最终验证目标硬件",
                "重新检查环境", "troubleshooting",
            )
        else:
            self.toolchain_gate.set_action(
                f"先准备 {device} 工具链", "未准备时不会允许开始转换，避免任务最后才因命令缺失失败。",
                f"准备 {device}", "troubleshooting",
            )

    def _reset_guide_progress(self) -> None:
        self.settings.onboarding_completed = False
        self.settings.guide_progress = {}
        self.settings.guide_content_version = GUIDE_CONTENT_VERSION
        self.guidance.progress_values = self.settings.guide_progress
        self.guide_page.progress_values = self.settings.guide_progress
        save_settings(self.settings, self.settings_path)
        self.guide_page._refresh_list(self.guide_page.search_edit.text())
        self._show_toast("教程进度已重置，下次启动会再次显示快速引导")

    def _refresh_conversion_next_action(self, *_args) -> None:
        if not hasattr(self, "conversion_next_action"):
            return
        if not self.model_path_edit.text().strip():
            self._conversion_next_target = "model"
            self.conversion_next_action.set_action("选择要转换的模型", "可使用训练得到的 best.pt，也可以导入已有 PT 或 ONNX。", "定位模型输入", "conversion")
        elif not self.calib_dir_edit.text().strip():
            self._conversion_next_target = "calibration"
            self.conversion_next_action.set_action("准备真实场景校准图片", "INT8 校准图应接近实际部署时的背景、光照和目标尺度。", "定位校准目录", "conversion")
        else:
            self._conversion_next_target = "start"
            self.conversion_next_action.set_action("执行转换前检查", "模型和校准集已填写，先检查设备、节点和后端，再开始转换。", "定位转换操作", "conversion")

    def _focus_conversion_next_action(self) -> None:
        target = getattr(self, "_conversion_next_target", "model")
        if target == "history":
            self._switch_workspace_page(PageId.HISTORY); return
        widget = {"model": self.model_path_edit, "calibration": self.calib_dir_edit, "start": self.start_btn}.get(target)
        if widget is not None:
            widget.setFocus(); self._flash_widget(widget)

    def _refresh_training_next_action(self, *_args) -> None:
        if not hasattr(self, "training_next_action"):
            return
        if self.train_thread and self.train_thread.isRunning():
            self._training_next_target = "logs"
            self.training_next_action.set_action("训练正在后台运行", "可以前往日志查看当前 epoch；不要重复启动同一训练任务。", "查看任务日志", "training")
        elif self.last_training_best and self.last_training_best.is_file():
            self._training_next_target = "best"
            self.training_next_action.set_action("最佳模型已经就绪", "可以分析曲线、继续训练，或把当前 best.pt 回填到转换流程。", "定位 best.pt 转换", "training")
        elif not self.train_data_edit.text().strip():
            self._training_next_target = "data"
            self.training_next_action.set_action("选择训练数据集", "先选择 data.yaml，系统才能统计图片并给出轮数建议。", "定位数据集", "training")
        elif not self.train_model_edit.text().strip():
            self._training_next_target = "model"
            self.training_next_action.set_action("准备对应 YOLO 权重", "选择当前 YOLO 系列的官方模型，或导入可信的本地权重。", "定位预训练模型", "training")
        else:
            self._training_next_target = "start"
            self.training_next_action.set_action("确认建议轮数并开始训练", "训练会在后台执行，patience 会在指标长期不改善时自动早停。", "定位开始训练", "training")

    def _focus_training_next_action(self) -> None:
        target = getattr(self, "_training_next_target", "data")
        if target == "logs":
            self._switch_workspace_page(PageId.LOGS); return
        widget = {
            "data": self.train_data_edit, "model": self.train_model_edit,
            "start": self.train_start_btn, "best": self.use_best_btn,
        }.get(target)
        if widget is not None:
            widget.setFocus(); self._flash_widget(widget)

    def _build_info_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("InfoPanel")
        panel.setFixedWidth(352)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 16)
        layout.setSpacing(14)

        panel_title = QLabel("任务控制台")
        panel_title.setObjectName("PanelTitle")
        panel_subtitle = QLabel("当前模型、后端、进度和快捷动作")
        panel_subtitle.setObjectName("PanelSubtitle")
        layout.addWidget(panel_title)
        layout.addWidget(panel_subtitle)

        context_card = QFrame()
        context_card.setObjectName("ContextPageCard")
        context_layout = QVBoxLayout(context_card)
        context_layout.setContentsMargins(12, 10, 12, 10)
        context_layout.setSpacing(3)
        self.context_page_title = QLabel("任务首页")
        self.context_page_title.setObjectName("ContextPageTitle")
        self.context_page_description = QLabel("常用任务与当前状态")
        self.context_page_description.setObjectName("ContextPageDescription")
        self.context_page_description.setWordWrap(True)
        context_layout.addWidget(self.context_page_title)
        context_layout.addWidget(self.context_page_description)
        layout.addWidget(context_card)

        self.status_card = self._build_card("运行状态", "后台任务进度")
        self.status_card.setObjectName("StatusCard")
        status_layout = self.status_card.layout()
        self.stage_label = QLabel("等待模型")
        self.stage_label.setObjectName("BigStageLabel")
        status_layout.addWidget(self.stage_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        status_layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_card)

        quick_card = self._build_card("快捷操作", "常用辅助入口")
        quick_card.setObjectName("QuickCard")
        quick_layout = quick_card.layout()
        parse_quick = QPushButton("重新解析当前模型")
        parse_quick.clicked.connect(self._parse_current_model)
        netron_quick = QPushButton("用 Netron 查看")
        netron_quick.clicked.connect(self._open_netron)
        logs_quick = QPushButton("打开任务日志")
        logs_quick.clicked.connect(lambda: self._switch_workspace_page(5))
        for btn in [parse_quick, netron_quick, logs_quick]:
            btn.setObjectName("QuickButton")
            quick_layout.addWidget(btn)
        layout.addWidget(quick_card)

        layout.addStretch(1)
        return panel

    def _build_card(self, title: str, subtitle: str | None = None) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        title_label = QLabel(title)
        title_label.setObjectName("CardTitle")
        layout.addWidget(title_label)
        if subtitle:
            subtitle_label = QLabel(subtitle)
            subtitle_label.setObjectName("CardSubtitle")
            subtitle_label.setWordWrap(True)
            layout.addWidget(subtitle_label)
        return card

    def _make_field_grid(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return grid

    def _make_action_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        return row

    def _field_label(self, text: str, help_text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("FieldLabel")
        label.setToolTip(help_text)
        return label

    def _set_help(self, widget: QWidget, help_text: str) -> QWidget:
        widget.setToolTip(help_text)
        return widget

    def _build_page_header(self, title: str, subtitle: str) -> QVBoxLayout:
        header = QVBoxLayout()
        header.setSpacing(4)
        heading = QLabel(title)
        heading.setObjectName("PageTitle")
        caption = QLabel(subtitle)
        caption.setObjectName("PageSubtitle")
        caption.setWordWrap(True)
        header.addWidget(heading)
        header.addWidget(caption)
        return header

    def _build_parameter_help_card(self, title: str, items: list[tuple[str, str]]) -> QFrame:
        card = self._build_card(title, "把鼠标停在输入框或标签上也能查看说明。")
        for name, desc in items:
            line = QLabel(f"<b>{name}</b>：{desc}")
            line.setObjectName("HelpLine")
            line.setWordWrap(True)
            card.layout().addWidget(line)
        return card

    def _build_convert_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("WorkspacePage")
        shell = QVBoxLayout(page)
        shell.setContentsMargins(22, 22, 22, 22)
        shell.setSpacing(14)

        hero = QFrame()
        hero.setObjectName("PageHero")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(18, 16, 18, 16)
        hero_layout.setSpacing(14)
        title_box = QVBoxLayout()
        title_box.setSpacing(4)
        heading = QLabel("模型转换流水线")
        heading.setObjectName("PageTitle")
        caption = QLabel("导入模型后自动解析结构，再确认设备、数据、节点并生成 MaixCAM / MaixCAM2 部署包")
        caption.setObjectName("PageSubtitle")
        title_box.addWidget(heading)
        title_box.addWidget(caption)
        hero_layout.addLayout(title_box, 1)
        hero_badge = QLabel("PT / ONNX -> Deploy Package")
        hero_badge.setObjectName("HeroBadge")
        hero_layout.addWidget(hero_badge)
        shell.addWidget(hero)

        self.conversion_next_action = NextActionBanner()
        self.conversion_next_action.set_action("选择要转换的模型", "可使用训练得到的 best.pt，也可以导入已有 PT 或 ONNX。", "定位模型输入", "conversion")
        self.conversion_next_action.actionRequested.connect(self._focus_conversion_next_action)
        self.conversion_next_action.learnMoreRequested.connect(self._open_guide_page)
        shell.addWidget(self.conversion_next_action)

        self.toolchain_gate = NextActionBanner()
        self.toolchain_gate.setObjectName("conversion_toolchain_gate")
        self.toolchain_gate.actionRequested.connect(self._open_environment_setup)
        self.toolchain_gate.learnMoreRequested.connect(self._open_guide_page)
        shell.addWidget(self.toolchain_gate)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("WorkspaceScrollContent")
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(14)

        top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.setObjectName("PipelineSplitter")
        self.pipeline_splitter = top_split

        left_column = QWidget()
        left_column.setObjectName("PipelineColumn")
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(14)

        right_column = QWidget()
        right_column.setObjectName("PipelineColumn")
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(14)

        drop_card = self._build_card("01  模型入口", "拖入 .pt / .onnx，或点击选择；导入后会自动解析。")
        drop_card.setObjectName("DropCard")
        file_layout = self._make_field_grid()
        file_layout.setColumnStretch(1, 1)
        self.model_path_edit = DropLineEdit((".onnx", ".pt"))
        self.model_path_edit.setMinimumHeight(46)
        self._set_help(self.model_path_edit, ".pt 会先按所选 YOLO 类型导出 ONNX；.onnx 会直接进入 MaixCAM/MaixCAM2 转换。")
        self.model_path_edit.fileDropped.connect(self._on_model_selected)
        browse_model = QPushButton("选择模型"); self.action_buttons.append(browse_model)
        browse_model.clicked.connect(self._browse_model)
        parse_btn = QPushButton("解析模型"); self.action_buttons.append(parse_btn)
        parse_btn.clicked.connect(self._parse_current_model)
        netron_btn = QPushButton("Netron"); self.action_buttons.append(netron_btn)
        netron_btn.clicked.connect(self._open_netron)
        file_layout.addWidget(self._field_label("模型文件", ".pt 会先导出 ONNX，.onnx 会直接转换为设备模型。"), 0, 0)
        file_layout.addWidget(self.model_path_edit, 0, 1, 1, 3)
        file_layout.addWidget(browse_model, 1, 1)
        file_layout.addWidget(parse_btn, 1, 2)
        file_layout.addWidget(netron_btn, 1, 3)
        drop_card.layout().addLayout(file_layout)
        self.workspace_preview_label = QLabel("输出位置：选择模型后自动生成")
        self.workspace_preview_label.setObjectName("WorkspacePreview")
        self.workspace_preview_label.setWordWrap(True)
        self.workspace_preview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        drop_card.layout().addWidget(self.workspace_preview_label)
        left_layout.addWidget(drop_card)

        device_card = self._build_card("02  设备策略", "设备会影响默认尺寸、输出模型类型和推荐节点策略。")
        device_card.setObjectName("StrategyCard")
        device_grid = self._make_field_grid()
        self.device_combo = QComboBox(); self.device_combo.addItems(["MaixCAM", "MaixCAM2"]); self.device_combo.currentTextChanged.connect(self._apply_device_preset); self.device_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card()); self.device_combo.currentTextChanged.connect(self._refresh_toolchain_gate)
        self.yolo_combo = QComboBox(); self.yolo_combo.addItems(SUPPORTED_YOLO_TYPES); self.yolo_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card())
        self.width_spin = QSpinBox(); self.width_spin.setRange(1, 4096)
        self.height_spin = QSpinBox(); self.height_spin.setRange(1, 4096)
        self.calib_count_spin = QSpinBox(); self.calib_count_spin.setRange(1, 100000)
        self._set_help(self.device_combo, "决定目标工具链和输出格式：MaixCAM 输出 cvimodel，MaixCAM2 输出 NPU/VNPU 双 axmodel。")
        self._set_help(self.yolo_combo, "决定 PT 导出模板、输出节点推荐策略，以及 .mud 中写入的 model_type。")
        self._set_help(self.width_spin, "期望导出宽度。Ultralytics 可能按 stride=32 自动对齐，最终以 ONNX 实际输入 shape 为准。")
        self._set_help(self.height_spin, "期望导出高度。YOLOv5 export.py 的 --img 参数是高在前、宽在后，本工具会自动处理。")
        device_grid.addWidget(self._field_label("目标设备", "MaixCAM 输出 .cvimodel；MaixCAM2 输出 NPU/VNPU 双 .axmodel。"), 0, 0); device_grid.addWidget(self.device_combo, 0, 1)
        device_grid.addWidget(self._field_label("YOLO 类型", "影响导出命令、输出节点推荐和 MUD model_type。"), 0, 2); device_grid.addWidget(self.yolo_combo, 0, 3)
        device_grid.addWidget(self._field_label("输入宽度", "模型输入宽度，导出后以 ONNX 实际 shape 为准。"), 1, 0); device_grid.addWidget(self.width_spin, 1, 1)
        device_grid.addWidget(self._field_label("输入高度", "模型输入高度，导出后以 ONNX 实际 shape 为准。"), 1, 2); device_grid.addWidget(self.height_spin, 1, 3)
        preset_row = self._make_action_row()
        for text, w, h in [("MaixCAM 320x224", 320, 224), ("MaixCAM2 640x480", 640, 480), ("MaixCAM2 320x240", 320, 240)]:
            btn = QPushButton(text)
            btn.setObjectName("GhostButton")
            btn.clicked.connect(lambda _=False, ww=w, hh=h: self._set_input_size(ww, hh))
            preset_row.addWidget(btn)
        self.device_hint_label = QLabel("MaixCAM 推荐 320x224；MaixCAM2 推荐 640x480 或 320x240")
        self.device_hint_label.setObjectName("HintText")
        device_card.layout().addLayout(device_grid)
        device_card.layout().addLayout(preset_row)
        device_card.layout().addWidget(self.device_hint_label)
        right_layout.addWidget(device_card)

        data_card = self._build_card("03  数据与节点", "labels、校准集、input/output 节点会写入部署包和命令变量。")
        data_card.setObjectName("DataCard")
        data_grid = self._make_field_grid()
        self.calib_dir_edit = QLineEdit()
        self._set_help(self.calib_dir_edit, "INT8 量化校准图片目录。图片应接近实际部署场景，数量由校准数量控制。")
        calib_btn = QPushButton("选择")
        calib_btn.clicked.connect(self._browse_calib_dir)
        self.test_image_edit = QLineEdit()
        self._set_help(self.test_image_edit, "tpu-mlir 转换验证用单张图片，不是训练图片。Docker 后端会先同步到安全工作目录。")
        test_btn = QPushButton("选择")
        test_btn.clicked.connect(self._browse_test_image)
        self._set_help(self.calib_count_spin, "用于 run_calibration.py 的 input_num，决定参与 INT8 校准的图片数量。")
        data_grid.addWidget(self._field_label("校准目录", "INT8 量化校准图片目录。"), 0, 0); data_grid.addWidget(self.calib_dir_edit, 0, 1); data_grid.addWidget(calib_btn, 0, 2)
        data_grid.addWidget(self._field_label("校准数量", "参与量化校准的图片数量。"), 1, 0); data_grid.addWidget(self.calib_count_spin, 1, 1)
        data_grid.addWidget(self._field_label("测试图片", "转换验证用输入图片，不参与训练。"), 2, 0); data_grid.addWidget(self.test_image_edit, 2, 1); data_grid.addWidget(test_btn, 2, 2)
        data_card.layout().addLayout(data_grid)
        label_btns = self._make_action_row()
        load_labels_btn = QPushButton("加载 labels")
        load_labels_btn.clicked.connect(self._browse_labels)
        recommend_btn = QPushButton("推荐输出节点")
        recommend_btn.clicked.connect(self._recommend_output_names)
        label_btns.addWidget(load_labels_btn); label_btns.addWidget(recommend_btn); label_btns.addStretch(1)
        self.labels_edit = QPlainTextEdit(); self.labels_edit.setPlaceholderText("可用逗号或换行分隔 labels")
        self.labels_edit.setMinimumHeight(110)
        self.input_name_edit = QLineEdit(); self.input_name_edit.setPlaceholderText("留空则使用 ONNX 第一个输入")
        self.output_names_edit = QLineEdit(); self.output_names_edit.setPlaceholderText("多个输出节点用逗号分隔")
        self.output_names_edit.textEdited.connect(self._mark_output_names_manual)
        self._set_help(self.labels_edit, "类别名列表，会写入 labels 文件和 .mud。顺序必须与训练数据类别顺序一致。")
        self._set_help(self.input_name_edit, "ONNX 输入 tensor 名。留空时使用解析到的第一个输入。")
        self._set_help(self.output_names_edit, "ONNX 输出 tensor 名，会传给转换器并写入部署参数。可用节点页搜索/推荐后回填。")
        data_card.layout().addLayout(label_btns)
        data_card.layout().addWidget(self._field_label("labels", "类别名列表，顺序必须与训练时一致。")); data_card.layout().addWidget(self.labels_edit)
        data_card.layout().addWidget(self._field_label("input_name", "ONNX 输入 tensor 名。")); data_card.layout().addWidget(self.input_name_edit)
        data_card.layout().addWidget(self._field_label("output_names", "ONNX 输出 tensor 名，决定转换器使用哪些输出。")); data_card.layout().addWidget(self.output_names_edit)
        left_layout.addWidget(data_card)

        help_card = self._build_parameter_help_card("参数说明", [
            ("模型文件", ".pt 会先导出 ONNX；.onnx 直接转换为设备模型。"),
            ("目标设备", "MaixCAM 生成 .cvimodel；MaixCAM2 生成 NPU/VNPU 双 .axmodel。"),
            ("YOLO 类型", "决定导出模板、节点推荐策略和 .mud 的 model_type。"),
            ("输入宽高", "期望输入尺寸，Ultralytics 会按 stride=32 对齐，最终以 ONNX shape 为准。"),
            ("校准目录/数量", "用于 INT8 量化校准，建议使用真实部署场景图片。"),
            ("测试图片", "用于 tpu-mlir 转换前后验证，不是训练数据。"),
            ("labels", "类别名称，会写入部署包；顺序必须和训练类别一致。"),
            ("input/output names", "ONNX tensor 名，决定转换入口和输出节点。"),
        ])
        help_card.setObjectName("HelpCard")
        right_layout.addWidget(help_card)

        self.overview_text = QPlainTextEdit(); self.overview_text.setReadOnly(True)
        self.overview_text.setObjectName("DetailText")
        self.overview_text.setPlaceholderText("解析模型后显示概览")
        overview_card = self._build_card("04  模型概览", "自动解析后的输入、输出、labels 和推断依据。")
        overview_card.setObjectName("OverviewCard")
        overview_card.layout().addWidget(self.overview_text)
        right_layout.addWidget(overview_card, 1)

        left_layout.addStretch(1)
        right_layout.addStretch(1)
        top_split.addWidget(left_column)
        top_split.addWidget(right_column)
        top_split.setStretchFactor(0, 3)
        top_split.setStretchFactor(1, 2)
        layout.addWidget(top_split)
        scroll.setWidget(content)
        shell.addWidget(scroll, 1)

        footer = QFrame()
        footer.setObjectName("ActionBar")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(14, 12, 14, 12)
        footer_layout.addWidget(QLabel("准备好后先做转换前检查/预览命令，再开始转换"), 1)
        check_btn = QPushButton("转换前检查"); self.action_buttons.append(check_btn)
        check_btn.clicked.connect(self._run_preflight_check_ui)
        preview_btn = QPushButton("预览命令"); self.action_buttons.append(preview_btn)
        preview_btn.clicked.connect(self._preview_commands)
        self.start_btn = QPushButton("开始转换"); self.action_buttons.append(self.start_btn)
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self._start_conversion)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setProperty("tone", "danger")
        self.cancel_btn.clicked.connect(self._cancel_task)
        self.cancel_btn.setEnabled(False)
        footer_layout.addWidget(check_btn)
        footer_layout.addWidget(preview_btn)
        footer_layout.addWidget(self.start_btn)
        footer_layout.addWidget(self.cancel_btn)
        shell.addWidget(footer)
        self.model_path_edit.textChanged.connect(self._refresh_conversion_next_action)
        self.calib_dir_edit.textChanged.connect(self._refresh_conversion_next_action)
        return page

    def _build_left_panel_legacy(self) -> QWidget:
        outer = QWidget()
        outer.setObjectName("LeftShell")
        outer.setMinimumWidth(500)
        outer.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        hero = QLabel("YOLO 模型转换工作台")
        hero.setObjectName("HeroTitle")
        sub = QLabel("拖入模型 → 解析结构 → 搜索节点 → 生成部署包")
        sub.setObjectName("HeroSubtitle")
        outer_layout.addWidget(hero)
        outer_layout.addWidget(sub)

        self.legacy_status_card = QFrame()
        self.legacy_status_card.setObjectName("StatusCard")
        status_layout = QVBoxLayout(self.legacy_status_card)
        status_layout.setContentsMargins(12, 10, 12, 10)
        status_layout.setSpacing(8)
        status_top = QHBoxLayout()
        self.legacy_stage_label = QLabel("当前阶段：等待模型")
        self.legacy_stage_label.setObjectName("StageLabel")
        self.legacy_backend_badge = QLabel("后端：auto")
        self.legacy_backend_badge.setObjectName("Badge")
        status_top.addWidget(self.legacy_stage_label, 1)
        status_top.addWidget(self.legacy_backend_badge)
        status_layout.addLayout(status_top)
        status_badges = QHBoxLayout()
        self.legacy_model_badge = QLabel("模型：未选择")
        self.legacy_model_badge.setObjectName("MutedBadge")
        self.legacy_yolo_badge = QLabel("YOLO：-")
        self.legacy_yolo_badge.setObjectName("MutedBadge")
        self.legacy_device_badge = QLabel("设备：-")
        self.legacy_device_badge.setObjectName("MutedBadge")
        for badge in [self.legacy_model_badge, self.legacy_yolo_badge, self.legacy_device_badge]:
            badge.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            status_badges.addWidget(badge)
        status_layout.addLayout(status_badges)
        self.legacy_progress_bar = QProgressBar()
        self.legacy_progress_bar.setVisible(False)
        self.legacy_progress_bar.setTextVisible(True)
        status_layout.addWidget(self.legacy_progress_bar)
        outer_layout.addWidget(self.legacy_status_card)

        self.toast_label = QLabel("就绪")
        self.toast_label.setObjectName("Toast")
        self.toast_label.setVisible(False)
        outer_layout.addWidget(self.toast_label)

        scroll = QScrollArea()
        scroll.setObjectName("LeftScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        page.setObjectName("LeftScrollContent")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(10)

        file_group = QGroupBox("模型输入")
        file_layout = QGridLayout(file_group)
        file_layout.setColumnStretch(1, 1)
        self.model_path_edit = DropLineEdit((".onnx", ".pt"))
        self.model_path_edit.fileDropped.connect(self._on_model_selected)
        browse_model = QPushButton("选择"); self.action_buttons.append(browse_model)
        browse_model.clicked.connect(self._browse_model)
        parse_btn = QPushButton("解析模型"); self.action_buttons.append(parse_btn)
        parse_btn.clicked.connect(self._parse_current_model)
        netron_btn = QPushButton("Netron 打开"); self.action_buttons.append(netron_btn)
        netron_btn.clicked.connect(self._open_netron)
        file_layout.addWidget(QLabel("模型文件"), 0, 0)
        file_layout.addWidget(self.model_path_edit, 0, 1, 1, 3)
        file_layout.addWidget(browse_model, 1, 1)
        file_layout.addWidget(parse_btn, 1, 2)
        file_layout.addWidget(netron_btn, 1, 3)
        layout.addWidget(file_group)

        params = QGroupBox("转换参数")
        form = QFormLayout(params)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.device_combo = QComboBox(); self.device_combo.addItems(["MaixCAM", "MaixCAM2"]); self.device_combo.currentTextChanged.connect(self._apply_device_preset); self.device_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card())
        self.yolo_combo = QComboBox(); self.yolo_combo.addItems(SUPPORTED_YOLO_TYPES); self.yolo_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card())
        self.width_spin = QSpinBox(); self.width_spin.setRange(1, 4096)
        self.height_spin = QSpinBox(); self.height_spin.setRange(1, 4096)
        self.calib_count_spin = QSpinBox(); self.calib_count_spin.setRange(1, 100000)
        self.calib_dir_edit = QLineEdit()
        calib_btn = QPushButton("选择")
        calib_btn.clicked.connect(self._browse_calib_dir)
        calib_row = QHBoxLayout(); calib_row.addWidget(self.calib_dir_edit); calib_row.addWidget(calib_btn)
        self.test_image_edit = QLineEdit()
        test_btn = QPushButton("选择")
        test_btn.clicked.connect(self._browse_test_image)
        test_row = QHBoxLayout(); test_row.addWidget(self.test_image_edit); test_row.addWidget(test_btn)
        form.addRow("目标设备", self.device_combo)
        form.addRow("YOLO 类型", self.yolo_combo)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("宽")); size_row.addWidget(self.width_spin)
        size_row.addWidget(QLabel("高")); size_row.addWidget(self.height_spin)
        form.addRow("输入尺寸", size_row)
        self.device_hint_label = QLabel("MaixCAM 推荐 320x224；MaixCAM2 推荐 640x480 或 320x240")
        self.device_hint_label.setObjectName("HintText")
        preset_row = QHBoxLayout()
        preset_320_btn = QPushButton("MaixCAM 320x224")
        preset_320_btn.clicked.connect(lambda: self._set_input_size(320, 224))
        preset_640_btn = QPushButton("MaixCAM2 640x480")
        preset_640_btn.clicked.connect(lambda: self._set_input_size(640, 480))
        preset_240_btn = QPushButton("MaixCAM2 320x240")
        preset_240_btn.clicked.connect(lambda: self._set_input_size(320, 240))
        preset_row.addWidget(preset_320_btn); preset_row.addWidget(preset_640_btn); preset_row.addWidget(preset_240_btn)
        form.addRow("文档预设", preset_row)
        form.addRow("说明", self.device_hint_label)
        form.addRow("校准图片目录", calib_row)
        form.addRow("校准图片数量", self.calib_count_spin)
        form.addRow("测试图片", test_row)
        layout.addWidget(params)

        labels_group = QGroupBox("Labels / 节点")
        labels_layout = QVBoxLayout(labels_group)
        label_btns = QHBoxLayout()
        load_labels_btn = QPushButton("加载 labels")
        load_labels_btn.clicked.connect(self._browse_labels)
        label_btns.addWidget(load_labels_btn)
        label_btns.addStretch(1)
        self.labels_edit = QPlainTextEdit(); self.labels_edit.setPlaceholderText("可用逗号或换行分隔 labels")
        self.labels_edit.setMinimumHeight(92)
        self.labels_edit.setMaximumHeight(150)
        self.input_name_edit = QLineEdit(); self.input_name_edit.setPlaceholderText("留空则使用 ONNX 第一个输入")
        self.output_names_edit = QLineEdit(); self.output_names_edit.setPlaceholderText("多个输出节点用逗号分隔")
        labels_layout.addLayout(label_btns)
        labels_layout.addWidget(QLabel("labels"))
        labels_layout.addWidget(self.labels_edit)
        labels_layout.addWidget(QLabel("input_name"))
        labels_layout.addWidget(self.input_name_edit)
        labels_layout.addWidget(QLabel("output_names"))
        labels_layout.addWidget(self.output_names_edit)
        layout.addWidget(labels_group)
        layout.addStretch(1)

        scroll.setWidget(page)
        outer_layout.addWidget(scroll, 1)

        footer = QFrame()
        footer.setObjectName("StickyFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(10, 10, 10, 10)
        preview_btn = QPushButton("预览命令"); self.action_buttons.append(preview_btn)
        preview_btn.clicked.connect(self._preview_commands)
        self.start_btn = QPushButton("开始转换"); self.action_buttons.append(self.start_btn)
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self._start_conversion)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setProperty("tone", "danger")
        self.cancel_btn.clicked.connect(self._cancel_task)
        self.cancel_btn.setEnabled(False)
        footer_layout.addWidget(preview_btn)
        footer_layout.addWidget(self.start_btn)
        footer_layout.addWidget(self.cancel_btn)
        outer_layout.addWidget(footer)
        return outer

    def _make_scroll_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("ResponsiveScrollPage")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page.setMinimumWidth(0)
        page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(page)
        return scroll

    def _build_section_card(self, title: str, subtitle: str | None = None) -> tuple[QGroupBox, QVBoxLayout]:
        group = QGroupBox(title)
        group.setObjectName("SectionCard")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(10)
        if subtitle:
            note = QLabel(subtitle)
            note.setWordWrap(True)
            note.setObjectName("HintText")
            layout.addWidget(note)
        return group, layout

    def _build_nodes_tab(self) -> QWidget:
        page = NodesPage()
        self.nodes_page = page
        self.node_search_edit = page.search_edit
        self.node_table = page.table
        self.node_detail_text = page.detail
        page.searchChanged.connect(self._refresh_node_table)
        page.selectionChanged.connect(self._show_selected_node_detail)
        page.copyRequested.connect(self._copy_selected_outputs)
        page.replaceRequested.connect(lambda: self._fill_selected_outputs(replace=True))
        page.appendRequested.connect(lambda: self._fill_selected_outputs(replace=False))
        page.recommendRequested.connect(self._recommend_output_names)
        page.locateRecommended.connect(self._locate_recommended_node)
        return page

    def _build_annotation_tab(self) -> QWidget:
        self.annotation_page = AnnotationPage(self.settings, self.settings_path, self.history_registry)
        self.annotation_page.datasetReady.connect(self._annotation_dataset_ready)
        self.annotation_page.trainRequested.connect(self._annotation_train_requested)
        self.annotation_page.incrementalMergeRequested.connect(self._annotation_incremental_merge_requested)
        self.annotation_page.guideRequested.connect(self._open_guide_page)
        self.annotation_page.capabilitiesChanged.connect(self._annotation_capabilities_changed)
        self.annotation_page.log.connect(self._append_log)
        return self.annotation_page

    def _build_history_tab(self) -> QWidget:
        self.history_page = HistoryPage(self.history_registry)
        self.history_page.datasetRequested.connect(self._history_use_dataset)
        self.history_page.trainingRequested.connect(self._history_use_training)
        self.history_page.conversionRequested.connect(self._history_use_conversion)
        self.history_page.bestModelRequested.connect(self._history_use_best)
        self.history_page.continueTrainingRequested.connect(self._history_continue_training)
        self.history_page.datasetExpansionRequested.connect(self._history_expand_dataset)
        self.history_page.guideRequested.connect(self._open_guide_page)
        return self.history_page

    def _build_command_tab(self) -> QWidget:
        page = OutputPage("命令预览", "集中展示转换前检查、环境自检、训练命令和 Docker 同步计划。", "预览输出", "暂无预览内容", "从转换页执行“转换前检查”或“预览命令”。")
        self.command_preview_text = page.editor
        return page

    def _build_training_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("WorkspacePage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(14)
        layout.addLayout(self._build_page_header("训练工作区", "预览训练命令、后台执行训练，并把 best.pt 回填到转换流水线。"))

        self.training_next_action = NextActionBanner()
        self.training_next_action.set_action("选择训练数据集", "先选择 data.yaml，系统才能统计图片并给出轮数建议。", "定位数据集", "training")
        self.training_next_action.actionRequested.connect(self._focus_training_next_action)
        self.training_next_action.learnMoreRequested.connect(self._open_guide_page)
        layout.addWidget(self.training_next_action)

        self.training_result_banner = QFrame()
        self.training_result_banner.setObjectName("TrainingResultBanner")
        result_layout = QGridLayout(self.training_result_banner)
        result_layout.setContentsMargins(16, 12, 16, 12)
        result_layout.setHorizontalSpacing(14)
        result_layout.setVerticalSpacing(4)
        result_title = QLabel("最佳模型已就绪")
        result_title.setObjectName("TrainingResultTitle")
        self.training_result_path_label = QLabel("")
        self.training_result_path_label.setObjectName("TrainingResultPath")
        self.training_result_path_label.setWordWrap(True)
        self.training_result_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.use_best_btn = QPushButton("使用 best.pt 转换")
        self.use_best_btn.setObjectName("PrimaryButton")
        self.use_best_btn.setEnabled(False)
        self.use_best_btn.clicked.connect(self._use_best_for_conversion)
        result_layout.addWidget(result_title, 0, 0)
        result_layout.addWidget(self.use_best_btn, 0, 1, 2, 1)
        result_layout.addWidget(self.training_result_path_label, 1, 0)
        result_layout.setColumnStretch(0, 1)
        self.training_result_banner.setVisible(False)
        layout.addWidget(self.training_result_banner)

        self.training_workspace_tabs = QTabWidget()
        self.training_workspace_tabs.setObjectName("TrainingWorkspaceTabs")
        config_page = QWidget()
        config_layout = QVBoxLayout(config_page)
        config_layout.setContentsMargins(4, 8, 4, 8)
        config_layout.setSpacing(12)

        basic_group, basic_layout = self._build_section_card(
            "01  训练模型",
            "YOLOv5 使用本地 train.py；YOLOv8 / YOLO11 / YOLO26 使用当前 Python 环境里的 Ultralytics。",
        )
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.train_data_edit = QLineEdit()
        data_btn = QPushButton("选择 data.yaml")
        data_btn.clicked.connect(self._browse_train_data)
        data_row = QHBoxLayout(); data_row.addWidget(self.train_data_edit); data_row.addWidget(data_btn)
        self.train_model_edit = QLineEdit()
        model_btn = QPushButton("选择模型/配置")
        model_btn.clicked.connect(self._browse_train_model)
        use_current_btn = QPushButton("使用转换页模型")
        use_current_btn.clicked.connect(self._use_current_model_for_training)
        model_row = QHBoxLayout(); model_row.addWidget(self.train_model_edit); model_row.addWidget(model_btn)
        self.train_yolo_combo = QComboBox(); self.train_yolo_combo.addItems(SUPPORTED_YOLO_TYPES); self.train_yolo_combo.setCurrentText("yolo11")
        self.pretrained_status_label = QLabel("官方预训练模型：正在检查")
        self.pretrained_status_label.setObjectName("HintText")
        self.prepare_model_btn = QPushButton("下载并准备官方模型")
        self.prepare_model_btn.clicked.connect(self._prepare_official_model)
        self.import_model_btn = QPushButton("导入离线 .pt")
        self.import_model_btn.clicked.connect(self._import_pretrained_model)
        self.cancel_model_btn = QPushButton("取消下载")
        self.cancel_model_btn.setEnabled(False); self.cancel_model_btn.clicked.connect(self.pretrained_manager.cancel)
        model_prepare_widget = QWidget(); model_prepare_row = QGridLayout(model_prepare_widget); model_prepare_row.setContentsMargins(0, 0, 0, 0)
        model_prepare_row.addWidget(self.pretrained_status_label, 0, 0, 1, 4)
        model_prepare_row.addWidget(self.prepare_model_btn, 1, 0); model_prepare_row.addWidget(self.import_model_btn, 1, 1)
        model_prepare_row.addWidget(use_current_btn, 1, 2); model_prepare_row.addWidget(self.cancel_model_btn, 1, 3)
        self.yolo_mirror_edit = QLineEdit(); self.yolo_mirror_edit.setPlaceholderText("可选，例如 https://mirror.example/{url}")
        self.yolo_mirror_label = QLabel("国内镜像模板")
        self.yolo_advanced_toggle = QPushButton("显示高级下载设置"); self.yolo_advanced_toggle.setCheckable(True)
        self.yolo_advanced_toggle.toggled.connect(self._toggle_yolo_download_advanced)
        model_prepare_row.addWidget(self.yolo_advanced_toggle, 2, 0, 1, 2)
        self.train_imgsz_spin = QSpinBox(); self.train_imgsz_spin.setRange(32, 4096); self.train_imgsz_spin.setSingleStep(32)
        self.train_epochs_spin = QSpinBox(); self.train_epochs_spin.setRange(1, 100000)
        self.train_batch_spin = QSpinBox(); self.train_batch_spin.setRange(-1, 100000)
        self.train_device_edit = QLineEdit()
        self.train_workers_spin = QSpinBox(); self.train_workers_spin.setRange(0, 256)
        self.train_patience_spin = QSpinBox(); self.train_patience_spin.setRange(0, 10000); self.train_patience_spin.setSpecialValueText("关闭早停")
        self.epoch_advice_label = QLabel("选择 data.yaml 后显示建议轮数"); self.epoch_advice_label.setObjectName("WorkspacePreview"); self.epoch_advice_label.setWordWrap(True)
        self.continuation_label = QLabel(""); self.continuation_label.setObjectName("WorkspacePreview"); self.continuation_label.setWordWrap(True); self.continuation_label.setVisible(False)
        self.train_project_edit = QLineEdit()
        self.train_name_edit = QLineEdit()
        self._set_help(self.train_data_edit, "训练数据集配置文件，通常包含 train/val 路径、nc 和 names。")
        self._set_help(self.train_model_edit, "预训练 .pt 权重或模型 .yaml 配置。YOLOv5 可用本地仓库权重；YOLOv8/YOLO11/YOLO26 走 Ultralytics。")
        self._set_help(self.train_yolo_combo, "YOLOv5 使用本地 train.py；YOLOv8/YOLO11/YOLO26 使用当前 Python 环境里的 Ultralytics。")
        self._set_help(self.train_imgsz_spin, "训练输入尺寸，通常建议使用 32 的倍数。尺寸越大越吃显存，但小目标可能更清晰。")
        self._set_help(self.train_epochs_spin, "训练轮数。轮数越多训练越久，过多可能过拟合。")
        self._set_help(self.train_batch_spin, "批大小，主要影响显存/内存。显存不足时调小，-1 由部分训练框架自动估计。")
        self._set_help(self.train_device_edit, "训练设备，例如 0、0,1 或 cpu。")
        self._set_help(self.train_workers_spin, "数据加载线程数。机械硬盘或 Windows 环境卡顿时可调低。")
        self._set_help(self.train_project_edit, "训练输出父目录。最终结果通常在 project/name 下。")
        self._set_help(self.train_name_edit, "本次训练 run 名称，用于区分不同实验。")
        form.addRow("数据集 data.yaml", data_row)
        form.addRow("预训练模型/配置", model_row)
        form.addRow("官方模型状态", model_prepare_widget)
        form.addRow(self.yolo_mirror_label, self.yolo_mirror_edit)
        form.addRow("YOLO 类型", self.train_yolo_combo)
        form.addRow("imgsz", self.train_imgsz_spin)
        form.addRow("epochs", self.train_epochs_spin)
        form.addRow("batch", self.train_batch_spin)
        form.addRow("device", self.train_device_edit)
        form.addRow("workers", self.train_workers_spin)
        form.addRow("早停 patience", self.train_patience_spin)
        form.addRow("轮数建议", self.epoch_advice_label)
        form.addRow("续训计划", self.continuation_label)
        form.addRow("project", self.train_project_edit)
        form.addRow("name", self.train_name_edit)
        self.train_workspace_preview_label = QLabel("训练输出：选择训练模型后自动生成编号目录")
        self.train_workspace_preview_label.setObjectName("WorkspacePreview")
        self.train_workspace_preview_label.setWordWrap(True)
        self.train_workspace_preview_label.setMinimumWidth(0)
        self.train_workspace_preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.train_workspace_preview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("下一次输出", self.train_workspace_preview_label)
        self.model_path_edit.textChanged.connect(self._refresh_workspace_previews)
        self.device_combo.currentTextChanged.connect(self._refresh_workspace_previews)
        self.yolo_combo.currentTextChanged.connect(self._refresh_workspace_previews)
        self.train_model_edit.textChanged.connect(self._refresh_workspace_previews)
        self.train_data_edit.textChanged.connect(self._refresh_workspace_previews)
        self.train_data_edit.textChanged.connect(self._refresh_epoch_advice)
        self.train_yolo_combo.currentTextChanged.connect(self._refresh_workspace_previews)
        self.train_yolo_combo.currentTextChanged.connect(self._refresh_pretrained_status)
        basic_layout.addLayout(form)
        config_layout.addWidget(basic_group)

        config_layout.addWidget(self._build_parameter_help_card("训练参数说明", [
            ("data.yaml", "数据集配置，决定训练/验证图片路径、类别数和类别名。"),
            ("预训练模型/配置", ".pt 表示从权重继续训练，.yaml 表示按结构新建模型。"),
            ("YOLO 类型", "YOLOv5 走本地 train.py；YOLOv8/YOLO11/YOLO26 走 Ultralytics。"),
            ("imgsz", "训练输入尺寸，建议 32 倍数；越大越耗显存。"),
            ("epochs", "训练轮数，决定完整遍历数据集的次数。"),
            ("batch", "每次迭代的图片数量，显存不足时优先调小。"),
            ("device", "训练设备，常用 0、0,1 或 cpu。"),
            ("workers", "数据加载线程数，影响数据读取速度和系统负载。"),
            ("project/name", "训练输出目录，best.pt、last.pt、results.csv 会写到这里。"),
        ]))

        actions_group, actions_layout = self._build_section_card("02  训练操作", "预览只生成命令；开始训练会在后台执行并实时输出日志。")
        actions = QGridLayout()
        check_env_btn = QPushButton("检测训练环境")
        check_env_btn.clicked.connect(self._refresh_training_environment)
        preview_btn = QPushButton("预览训练命令")
        preview_btn.clicked.connect(self._preview_training_command)
        self.train_start_btn = QPushButton("开始训练")
        self.train_start_btn.setObjectName("PrimaryButton")
        self.train_start_btn.clicked.connect(self._start_training)
        self.train_cancel_btn = QPushButton("取消训练")
        self.train_cancel_btn.setProperty("tone", "danger")
        self.train_cancel_btn.setEnabled(False)
        self.train_cancel_btn.clicked.connect(self._cancel_training)
        actions.addWidget(check_env_btn, 0, 0); actions.addWidget(preview_btn, 0, 1); actions.addWidget(self.train_start_btn, 0, 2)
        actions.addWidget(self.train_cancel_btn, 1, 0)
        actions.setColumnStretch(3, 1)
        actions_layout.addLayout(actions)
        self.training_env_label = QLabel("训练环境：尚未检测")
        self.training_env_label.setObjectName("HintText")
        self.training_env_label.setWordWrap(True)
        self.training_repair_btn = QPushButton("修复训练依赖")
        self.training_repair_btn.setVisible(False)
        self.training_repair_btn.clicked.connect(self._repair_training_environment)
        env_row = QHBoxLayout()
        env_row.addWidget(self.training_env_label, 1)
        env_row.addWidget(self.training_repair_btn)
        actions_layout.addLayout(env_row)
        self.training_result_text = QPlainTextEdit(); self.training_result_text.setReadOnly(True)
        self.training_result_text.setObjectName("DetailText")
        self.training_result_text.setPlaceholderText("训练结果、best.pt / last.pt / results.csv 会显示在这里")
        self.training_result_text.setMinimumHeight(220)
        actions_layout.addWidget(self.training_result_text)
        config_layout.addWidget(actions_group)
        config_layout.addStretch(1)
        self.training_analysis_page = TrainingAnalysisPage()
        self.training_analysis_page.installDependenciesRequested.connect(self._install_analysis_dependencies)
        self.training_analysis_page.continueTrainingRequested.connect(self._analysis_continue_training)
        self.training_analysis_page.bestModelAvailable.connect(self._analysis_best_model_available)
        self.training_workspace_tabs.addTab(self._make_scroll_page(config_page), "训练配置")
        self.training_workspace_tabs.addTab(self.training_analysis_page, "监控与分析")
        layout.addWidget(self.training_workspace_tabs, 1)
        self.train_data_edit.textChanged.connect(self._refresh_training_next_action)
        self.train_model_edit.textChanged.connect(self._refresh_training_next_action)
        return page

    def _build_template_tab(self) -> QWidget:
        page = QWidget()
        page.setObjectName("WorkspacePage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(14)
        layout.addLayout(self._build_page_header("设置与模板", "集中管理 Python、Docker、默认参数和高级命令模板。"))

        settings_nav = QFrame()
        settings_nav.setObjectName("SettingsNav")
        settings_nav_layout = QHBoxLayout(settings_nav)
        settings_nav_layout.setContentsMargins(8, 8, 8, 8)
        settings_nav_layout.setSpacing(8)
        settings_nav_buttons: dict[str, QPushButton] = {}
        for key, label in [
            ("theme", "界面"),
            ("environment", "Python 环境"),
            ("backend", "Docker 后端"),
            ("defaults", "默认参数"),
            ("templates", "高级模板"),
        ]:
            button = QPushButton(label)
            button.setObjectName("SettingsNavButton")
            settings_nav_buttons[key] = button
            settings_nav_layout.addWidget(button)
        settings_nav_layout.addStretch(1)
        layout.addWidget(settings_nav)

        theme_group, theme_layout = self._build_section_card(
            "01  界面主题",
            "深夜模式降低亮度和蓝色饱和度；白天模式使用暖白背景，适合明亮环境。",
        )
        theme_row = QHBoxLayout()
        self.settings_theme_combo = QComboBox()
        self.settings_theme_combo.addItem("深夜模式", "night")
        self.settings_theme_combo.addItem("白天模式", "day")
        self.settings_theme_combo.setToolTip("切换后立即保存到 settings.yaml。")
        self.settings_theme_combo.currentIndexChanged.connect(lambda _=0: self._set_theme_mode(self.settings_theme_combo.currentData()))
        reset_guides_btn = QPushButton("重置教程进度")
        reset_guides_btn.clicked.connect(self._reset_guide_progress)
        theme_row.addWidget(self.settings_theme_combo)
        theme_row.addWidget(reset_guides_btn)
        theme_row.addStretch(1)
        theme_layout.addLayout(theme_row)
        layout.addWidget(theme_group)

        env_group, env_layout = self._build_section_card(
            "02  Python / Conda 环境",
            "训练、导出和 Netron 都优先使用这里选择的 Python；YOLOv8 / YOLO11 / YOLO26 通过该环境里的 Ultralytics 执行。",
        )
        env_form = QFormLayout()
        env_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.conda_env_combo = QComboBox(); self.conda_env_edit = QLineEdit()
        self.python_executable_edit = QLineEdit()
        refresh_env_btn = QPushButton("刷新环境"); refresh_env_btn.clicked.connect(self._refresh_envs)
        browse_python_btn = QPushButton("浏览 python.exe"); browse_python_btn.clicked.connect(self._browse_python_executable)
        test_env_btn = QPushButton("测试环境"); test_env_btn.clicked.connect(self._test_selected_environment)
        env_row = QHBoxLayout(); env_row.addWidget(self.conda_env_combo); env_row.addWidget(refresh_env_btn); env_row.addWidget(test_env_btn)
        py_row = QHBoxLayout(); py_row.addWidget(self.python_executable_edit); py_row.addWidget(browse_python_btn)
        self.data_root_edit = QLineEdit(str(self.storage_layout.root)); self.data_root_edit.setReadOnly(True)
        open_data_btn = QPushButton("打开数据目录"); open_data_btn.clicked.connect(self._open_data_root)
        self.cleanup_cache_btn = QPushButton("清理缓存")
        self.cleanup_cache_btn.clicked.connect(self._open_cleanup_dialog)
        self.action_buttons.append(self.cleanup_cache_btn)
        data_root_row = QHBoxLayout(); data_root_row.addWidget(self.data_root_edit); data_root_row.addWidget(open_data_btn); data_root_row.addWidget(self.cleanup_cache_btn)
        setup_actions = QHBoxLayout()
        self.environment_setup_btn = QPushButton("重新运行环境向导"); self.environment_setup_btn.setObjectName("environment_setup_button"); self.environment_setup_btn.clicked.connect(self._open_environment_setup)
        repair_converter_btn = QPushButton("修复转换环境"); repair_converter_btn.clicked.connect(self._open_environment_setup)
        prepare_other_btn = QPushButton("准备另一设备"); prepare_other_btn.clicked.connect(self._open_environment_setup)
        import_toolchain_btn = QPushButton("导入离线工具链"); import_toolchain_btn.clicked.connect(self._open_environment_setup)
        for button in (self.environment_setup_btn, repair_converter_btn, prepare_other_btn, import_toolchain_btn): setup_actions.addWidget(button)
        setup_actions.addStretch(1)
        self.storage_summary_label = QLabel("正在统计项目数据占用...")
        self.storage_summary_label.setObjectName("HintText"); self.storage_summary_label.setWordWrap(True)
        self.output_dir_edit = QLineEdit()
        self.output_mode_combo = QComboBox(); self.output_mode_combo.addItem("跟随模型工作区", "model_workspace"); self.output_mode_combo.addItem("自定义输出目录", "custom")
        self.output_mode_combo.currentIndexChanged.connect(self._toggle_output_mode)
        self.workspace_directory_edit = QLineEdit()
        self._set_help(self.conda_env_combo, "当前任务使用的 Conda 环境名称。切换后会尝试同步 Python 路径。")
        self._set_help(self.python_executable_edit, "训练、PT 导出和 Netron 启动所用 Python。不同任务可以选择不同环境。")
        self._set_help(self.output_dir_edit, "转换包、训练 runs 和命令日志的默认输出位置。")
        env_form.addRow("Conda 环境", env_row)
        env_form.addRow("Python 路径", py_row)
        env_form.addRow("统一数据目录", data_root_row)
        env_form.addRow("首次配置", setup_actions)
        deep_probe_actions = QHBoxLayout()
        initial_deep_status = {
            "available": "深度检测：已完成",
            "denied": "深度检测：UAC 已取消",
            "failed": "深度检测：失败",
            "stale": "深度检测：结果已过期",
        }.get(self.settings.deep_probe_status, "深度检测：未执行")
        self.deep_probe_status_label = QLabel(initial_deep_status)
        self.deep_probe_status_label.setObjectName("HintText")
        self.deep_probe_status_label.setWordWrap(True)
        self.deep_probe_btn = QPushButton("深度只读检测")
        self.deep_probe_btn.setObjectName("deep_environment_probe")
        self.deep_probe_btn.clicked.connect(self._start_deep_environment_probe)
        self.action_buttons.append(self.deep_probe_btn)
        deep_probe_actions.addWidget(self.deep_probe_status_label, 1)
        deep_probe_actions.addWidget(self.deep_probe_btn)
        env_form.addRow("系统与 Docker", deep_probe_actions)
        annotation_actions = QHBoxLayout()
        self.annotation_capability_settings_label = QLabel("自动标注能力：正在检查")
        self.annotation_capability_settings_label.setObjectName("HintText")
        annotation_recheck_btn = QPushButton("重新检测自动标注环境")
        annotation_recheck_btn.setObjectName("annotation_capability_recheck")
        annotation_recheck_btn.clicked.connect(self._recheck_annotation_capabilities)
        annotation_actions.addWidget(self.annotation_capability_settings_label, 1)
        annotation_actions.addWidget(annotation_recheck_btn)
        env_form.addRow("自动标注模型", annotation_actions)
        env_form.addRow("存储占用", self.storage_summary_label)
        env_form.addRow("输出组织方式", self.output_mode_combo)
        env_form.addRow("工作区目录名", self.workspace_directory_edit)
        env_form.addRow("自定义输出目录", self.output_dir_edit)
        env_layout.addLayout(env_form)
        layout.addWidget(env_group)

        backend_group, backend_layout = self._build_section_card(
            "03  Docker / Native 后端",
            "Windows PATH 缺失不代表 Docker 不可用；auto 会优先 native，其次使用正在运行的 Docker 容器。",
        )
        backend_form = QFormLayout()
        backend_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.maixcam_backend_combo = QComboBox(); self.maixcam_backend_combo.addItems(["auto", "native", "docker"]); self.maixcam_backend_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card())
        self.maixcam_container_edit = QLineEdit(); self.maixcam_container_edit.textChanged.connect(lambda _=None: self._refresh_status_card())
        self.maixcam2_backend_combo = QComboBox(); self.maixcam2_backend_combo.addItems(["auto", "native", "docker"]); self.maixcam2_backend_combo.currentTextChanged.connect(lambda _=None: self._refresh_status_card())
        self.maixcam2_container_edit = QLineEdit(); self.maixcam2_container_edit.textChanged.connect(lambda _=None: self._refresh_status_card())
        self._set_help(self.maixcam_backend_combo, "MaixCAM 转换后端。auto 会优先 Windows PATH，其次 Docker 容器。")
        self._set_help(self.maixcam_container_edit, "MaixCAM/tpu-mlir Docker 容器名。已采用的停止容器会自动启动；只有本地兼容镜像时会创建应用专用容器。")
        self._set_help(self.maixcam2_backend_combo, "MaixCAM2/Pulsar2 转换后端。auto 会优先 native，其次 Docker。")
        self._set_help(self.maixcam2_container_edit, "MaixCAM2/Pulsar2 Docker 容器名。已采用的停止容器会自动启动；只有本地兼容镜像时会创建应用专用容器。")
        backend_form.addRow("MaixCAM 后端", self.maixcam_backend_combo)
        backend_form.addRow("MaixCAM Docker 容器", self.maixcam_container_edit)
        backend_form.addRow("MaixCAM2 后端", self.maixcam2_backend_combo)
        backend_form.addRow("MaixCAM2 Docker 容器", self.maixcam2_container_edit)
        backend_layout.addLayout(backend_form)
        layout.addWidget(backend_group)

        safety_group, safety_layout = self._build_section_card(
            "04  安全状态",
            "Docker 临时文件只允许写入 maix_yolo_converter 子目录，禁止清理 /workspace 或 /workspace/data 挂载根目录。",
        )
        self.docker_safety_text = QPlainTextEdit()
        self.docker_safety_text.setReadOnly(True)
        self.docker_safety_text.setObjectName("DetailText")
        self.docker_safety_text.setMaximumHeight(150)
        refresh_safety_btn = QPushButton("刷新安全状态")
        refresh_safety_btn.clicked.connect(self._refresh_docker_safety_status)
        safety_layout.addWidget(self.docker_safety_text)
        safety_layout.addWidget(refresh_safety_btn)
        layout.addWidget(safety_group)

        scripts_group, scripts_layout = self._build_section_card(
            "05  YOLOv5 专用脚本",
            "只有 YOLOv5 使用本地 train.py / export.py；YOLOv8 / YOLO11 / YOLO26 不需要填写这些路径。",
        )
        scripts_form = QFormLayout()
        scripts_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.yolov5_export_edit = QLineEdit(); self.yolov5_train_edit = QLineEdit()
        self._set_help(self.yolov5_export_edit, "仅 YOLOv5 使用的 export.py 路径。YOLOv8/YOLO11/YOLO26 不需要填写。")
        self._set_help(self.yolov5_train_edit, "仅 YOLOv5 使用的 train.py 路径。YOLOv8/YOLO11/YOLO26 使用 Ultralytics。")
        scripts_form.addRow("YOLOv5 专用 export.py 路径", self.yolov5_export_edit)
        scripts_form.addRow("YOLOv5 专用 train.py 路径", self.yolov5_train_edit)
        scripts_layout.addLayout(scripts_form)
        layout.addWidget(scripts_group)

        defaults_group, defaults_layout = self._build_section_card(
            "06  文档默认参数",
            "通常不要改：mean=0、scale=1/255、RGB、NCHW、keep_aspect_ratio、cv181x、AX620E、YOLOv5 anchors。",
        )
        defaults_form = QFormLayout()
        defaults_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.mean_edit = QLineEdit(); self.scale_edit = QLineEdit(); self.anchors_edit = QLineEdit()
        self._set_help(self.mean_edit, "图像预处理均值，Sipeed 文档默认 0,0,0；通常不要改。")
        self._set_help(self.scale_edit, "图像预处理缩放，默认 1/255；通常不要改。")
        self._set_help(self.anchors_edit, "YOLOv5 anchors，仅 YOLOv5 MUD/后处理相关；YOLOv8/YOLO11/YOLO26 不使用。")
        defaults_form.addRow("mean", self.mean_edit)
        defaults_form.addRow("scale", self.scale_edit)
        defaults_form.addRow("YOLOv5 anchors", self.anchors_edit)
        defaults_layout.addLayout(defaults_form)
        self.advanced_toggle = QCheckBox("显示/编辑高级命令模板")
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.stateChanged.connect(self._toggle_advanced_defaults)
        restore_btn = QPushButton("恢复文档默认模板")
        restore_btn.clicked.connect(self._restore_default_templates)
        default_actions = QHBoxLayout(); default_actions.addWidget(self.advanced_toggle); default_actions.addStretch(1); default_actions.addWidget(restore_btn)
        defaults_layout.addLayout(default_actions)
        self.doc_defaults_note = QLabel("日常只需改模型、设备、尺寸、labels、校准集；模板是高级项。")
        self.doc_defaults_note.setWordWrap(True); self.doc_defaults_note.setObjectName("HintText")
        defaults_layout.addWidget(self.doc_defaults_note)
        layout.addWidget(defaults_group)

        layout.addWidget(self._build_parameter_help_card("设置参数说明", [
            ("Python 环境", "训练、PT 导出和 Netron 会使用这里的 python.exe。"),
            ("Docker / Native 后端", "Windows PATH MISSING 只代表宿主机找不到命令，不代表 Docker 容器不可用。"),
            ("YOLOv5 专用脚本", "只有 YOLOv5 需要本地 train.py/export.py；YOLOv8/YOLO11/YOLO26 使用 Ultralytics。"),
            ("文档默认参数", "mean、scale、RGB、NCHW、cv181x、AX620E 等通常按文档默认值保留。"),
            ("高级命令模板", "用于适配本机已有 tpu-mlir、Pulsar2、Docker、WSL 或 Conda 命令。"),
        ]))

        self.template_group, template_layout = self._build_section_card("高级命令模板", "修改前建议先备份 settings.yaml；可一键恢复默认模板。")
        self.pt_yolov5_template = QTextEdit(); self.pt_ultra_template = QTextEdit(); self.train_yolov5_template = QTextEdit(); self.train_ultra_template = QTextEdit()
        self.maixcam_template = QTextEdit(); self.maixcam2_template = QTextEdit(); self.maixcam_docker_template = QTextEdit(); self.maixcam2_docker_template = QTextEdit()
        for title, editor in [
            ("PT -> ONNX: YOLOv5", self.pt_yolov5_template),
            ("PT -> ONNX: YOLOv8/YOLO11/YOLO26", self.pt_ultra_template),
            ("训练: YOLOv5", self.train_yolov5_template),
            ("训练: YOLOv8/YOLO11/YOLO26", self.train_ultra_template),
            ("MaixCAM / tpu-mlir", self.maixcam_template),
            ("MaixCAM2 / Pulsar2", self.maixcam2_template),
            ("MaixCAM Docker / sophgo/tpu-mlir", self.maixcam_docker_template),
            ("MaixCAM2 Docker / AXERA Pulsar2", self.maixcam2_docker_template),
        ]:
            label = QLabel(title)
            label.setObjectName("TemplateTitle")
            template_layout.addWidget(label)
            editor.setMinimumHeight(78)
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            template_layout.addWidget(editor)
        layout.addWidget(self.template_group)

        save_btn = QPushButton("保存 settings.yaml")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self._save_settings_from_ui)
        layout.addWidget(save_btn)
        layout.addStretch(1)
        scroll = self._make_scroll_page(page)
        section_targets = {
            "theme": theme_group,
            "environment": env_group,
            "backend": backend_group,
            "defaults": defaults_group,
            "templates": self.template_group,
        }
        for key, button in settings_nav_buttons.items():
            button.clicked.connect(lambda _=False, target=section_targets[key]: scroll.ensureWidgetVisible(target, 0, 24))
        return scroll

    def _build_log_tab(self) -> QWidget:
        page = OutputPage("任务日志", "实时输出解析、训练、转换和 Netron 调用过程，便于定位问题。", "运行输出", "暂无任务日志", "解析、训练或转换开始后，运行日志会显示在这里。")
        self.log_text = page.editor
        return page

    def _theme_tokens(self) -> dict[str, str]:
        return theme_tokens(getattr(self.settings, "theme_mode", "night"))

    def _apply_design_system(self) -> None:
        t = self._theme_tokens()
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background: {t["bg"]};
                color: {t["text"]};
                font-family: Microsoft YaHei UI, Microsoft YaHei, Segoe UI Variable;
                font-size: 13px;
            }}
            QLabel {{
                background: transparent;
                color: {t["text"]};
            }}
            QWidget#AppRoot, QWidget#Workspace, QWidget#WorkspacePage, QWidget#WorkspaceScrollContent,
            QWidget#HomeScrollContent, QWidget#NavScrollContent {{
                background: {t["bg"]};
            }}
            QFrame#CenterShell {{
                background: {t["bg"]};
            }}
            QFrame#TopBar {{
                background: {t["bg_alt"]};
                border-bottom: 1px solid {t["border"]};
            }}
            QLabel#TopBarTitle {{
                color: {t["title"]};
                font-size: 18px;
                font-weight: 900;
                font-family: Bahnschrift, Microsoft YaHei UI;
            }}
            QLabel#TopBarSubtitle {{
                color: {t["muted"]};
                font-size: 12px;
            }}
            QLabel#WorkspaceLabel {{
                color: {t["muted"]};
                font-family: Bahnschrift, Microsoft YaHei UI;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: 1px;
            }}
            QLabel#WorkspacePreview {{
                color: {t["recommended"]};
                background: {t["recommended_soft"]};
                border: 1px solid {t["recommended"]};
                border-radius: 9px;
                padding: 8px 10px;
                font-family: Cascadia Mono, Consolas, Microsoft YaHei UI;
                font-size: 11px;
            }}
            QLabel#TopChip {{
                color: {t["text"]};
                background: {t["card"]};
                border: 1px solid {t["border"]};
                border-radius: 13px;
                padding: 8px 12px;
                font-weight: 800;
            }}
            QPushButton#SearchButton, QPushButton#HelpButton {{
                background: {t["input"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 13px;
                color: {t["muted"]};
                padding: 8px 14px;
                text-align: left;
            }}
            QPushButton#SearchButton:hover, QPushButton#HelpButton:hover {{
                color: {t["title"]};
                border-color: {t["primary"]};
                background: {t["primary_soft"]};
            }}
            QFrame#ContextPanelShell {{
                background: {t["panel"]};
                border-left: 1px solid {t["border"]};
            }}
            QPushButton#ContextToggle {{
                background: {t["panel_alt"]};
                border: 0;
                border-bottom: 1px solid {t["border"]};
                border-radius: 0;
                color: {t["muted"]};
                min-height: 32px;
            }}
            QFrame#ContextPageCard {{
                background: {t["primary_soft"]};
                border: 1px solid {t["primary"]};
                border-radius: 12px;
            }}
            QLabel#ContextPageTitle {{ color: {t["title"]}; font-weight: 900; }}
            QLabel#ContextPageDescription {{ color: {t["muted"]}; font-size: 12px; }}
            QFrame#NavPanel {{
                background: {t["panel"]};
                border-right: 1px solid {t["border"]};
            }}
            QFrame#InfoPanel {{
                background: {t["panel"]};
                border-left: 1px solid {t["border"]};
            }}
            QFrame#BrandCard, QFrame#NavButtonGroup {{
                background: {t["panel_alt"]};
                border: 1px solid {t["border"]};
                border-radius: 18px;
            }}
            QLabel#NavTitle {{
                color: {t["title"]};
                font-size: 23px;
                font-weight: 900;
                letter-spacing: 1px;
            }}
            QLabel#NavSubtitle {{
                color: {t["muted"]};
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 1px;
            }}
            QLabel#NavSectionLabel {{
                color: {t["accent"]};
                font-size: 11px;
                font-weight: 900;
                letter-spacing: 1px;
                padding-left: 4px;
            }}
            QLabel#PanelTitle {{
                color: {t["title"]};
                font-size: 20px;
                font-weight: 900;
            }}
            QLabel#PanelSubtitle {{
                color: {t["muted"]};
                font-size: 12px;
            }}
            QFrame#PageHero {{
                background: {t["card"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 22px;
            }}
            QLabel#HeroBadge {{
                color: {t["primary_hover"]};
                background: {t["primary_soft"]};
                border: 1px solid {t["primary"]};
                border-radius: 14px;
                padding: 9px 13px;
                font-weight: 900;
            }}
            QLabel#PageTitle {{
                color: {t["title"]};
                font-size: 27px;
                font-weight: 900;
                font-family: Bahnschrift, Microsoft YaHei UI;
            }}
            QLabel#HomeEyebrow {{
                color: {t["accent"]};
                font-family: Bahnschrift, Microsoft YaHei UI;
                font-size: 11px;
                font-weight: 900;
                letter-spacing: 2px;
            }}
            QLabel#HomeTitle {{
                color: {t["title"]};
                font-family: Bahnschrift, Microsoft YaHei UI;
                font-size: 32px;
                font-weight: 900;
            }}
            QLabel#HomeSubtitle {{ color: {t["muted"]}; font-size: 14px; }}
            QFrame#HomeStatusCard {{
                background: {t["card"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 18px;
            }}
            QFrame#NextActionBanner {{
                background: {t["primary_soft"]};
                border: 1px solid {t["primary"]};
                border-radius: 14px;
            }}
            QLabel#NextActionTitle {{ color: {t["title"]}; font-size: 15px; font-weight: 900; }}
            QLabel#NextActionDetail {{ color: {t["muted"]}; }}
            QFrame#CoachMarkCard {{
                background: {t["card"]};
                border: 2px solid {t["primary"]};
                border-radius: 18px;
            }}
            QScrollArea#CoachContentScroll, QWidget#CoachContent {{ background: transparent; }}
            QLabel#CoachCounter {{ color: {t["accent"]}; font-size: 11px; font-weight: 900; }}
            QLabel#CoachTitle {{ color: {t["title"]}; font-size: 20px; font-weight: 900; }}
            QLabel#CoachBody {{ color: {t["text"]}; font-size: 13px; }}
            QLabel#CoachNote {{ color: {t["warning"]}; background: {t["warning_soft"]}; border-radius: 8px; padding: 8px; }}
            QListWidget#GuideList {{
                background: {t["panel_alt"]};
                border: 1px solid {t["border"]};
                border-radius: 14px;
                padding: 6px;
            }}
            QListWidget#GuideList::item {{ padding: 10px; margin: 3px; border-radius: 9px; }}
            QListWidget#GuideList::item:selected {{ background: {t["primary_soft"]}; color: {t["title"]}; }}
            QFrame#HomeMetric {{
                background: {t["input"]};
                border: 1px solid {t["border"]};
                border-radius: 12px;
            }}
            QLabel#HomeMetricLabel {{ color: {t["muted"]}; font-size: 11px; font-weight: 800; }}
            QLabel#HomeMetricValue {{ color: {t["title"]}; font-size: 15px; font-weight: 900; }}
            QFrame#ModuleCard {{
                background: {t["card"]};
                border: 1px solid {t["border"]};
                border-radius: 18px;
            }}
            QFrame#ModuleCard:hover {{
                background: {t["card_alt"]};
                border-color: {t["primary"]};
            }}
            QFrame#ModuleCard:focus {{
                background: {t["card_alt"]};
                border: 2px solid {t["primary"]};
            }}
            QLabel#ModuleIcon {{
                background: {t["primary_soft"]};
                border: 1px solid {t["primary"]};
                border-radius: 12px;
            }}
            QLabel#ModuleTitle {{ color: {t["title"]}; font-size: 15px; font-weight: 900; }}
            QLabel#ModuleDescription {{ color: {t["muted"]}; font-size: 12px; }}
            QLabel#ModuleArrow {{ color: {t["primary"]}; font-size: 28px; font-weight: 900; }}
            QLabel#PageSubtitle {{
                color: {t["muted"]};
                font-size: 13px;
            }}
            QLabel#CardTitle {{
                color: {t["title"]};
                font-size: 16px;
                font-weight: 800;
            }}
            QLabel#CardSubtitle, QLabel#HintText, QLabel#HelpLine {{
                color: {t["muted"]};
            }}
            QLabel#FieldLabel, QLabel#TemplateTitle {{
                color: {t["accent"]};
                font-weight: 800;
            }}
            QLabel#BigStageLabel {{
                color: {t["title"]};
                background: {t["primary_soft"]};
                border: 1px solid {t["primary"]};
                border-radius: 14px;
                padding: 13px;
                font-size: 16px;
                font-weight: 800;
            }}
            QLabel#BigStageLabel[tone="busy"] {{
                color: {t["primary_hover"]};
                border-color: {t["primary"]};
            }}
            QLabel#BigStageLabel[tone="success"] {{
                color: {t["success"]};
                background: {t["success_soft"]};
                border-color: {t["success"]};
            }}
            QLabel#BigStageLabel[tone="error"] {{
                color: {t["danger"]};
                background: {t["danger_soft"]};
                border-color: {t["danger"]};
            }}
            QLabel#Toast {{
                background: {t["info_soft"]};
                color: {t["info"]};
                border: 1px solid {t["info"]};
                border-radius: 14px;
                padding: 10px;
                font-weight: 800;
            }}
            QLabel#Toast[tone="success"] {{
                background: {t["success_soft"]};
                color: {t["success"]};
                border-color: {t["success"]};
            }}
            QLabel#Toast[tone="warning"] {{
                background: {t["warning_soft"]};
                color: {t["warning"]};
                border-color: {t["warning"]};
            }}
            QLabel#Toast[tone="error"] {{
                background: {t["danger_soft"]};
                color: {t["danger"]};
                border-color: {t["danger"]};
            }}
            QFrame#Card, QFrame#DropCard, QFrame#ActionBar {{
                background: {t["card"]};
                border: 1px solid {t["border"]};
                border-radius: 18px;
            }}
            QFrame#RecommendationPanel {{
                background: {t["surface_raised"]};
                border: 1px solid {t["recommended"]};
                border-radius: 14px;
            }}
            QFrame#TrainingResultBanner {{
                background: {t["success_soft"]};
                border: 1px solid {t["success"]};
                border-radius: 14px;
            }}
            QLabel#TrainingResultTitle {{
                color: {t["success"]};
                font-size: 15px;
                font-weight: 900;
            }}
            QLabel#TrainingResultPath {{
                color: {t["muted"]};
                font-size: 12px;
            }}
            QLabel#RecommendationTitle {{
                color: {t["title"]};
                font-size: 17px;
                font-weight: 900;
            }}
            QLabel#RecommendationMeta {{ color: {t["muted"]}; font-size: 12px; }}
            QLabel#RecommendationCount {{
                color: {t["recommended"]};
                background: {t["recommended_soft"]};
                border: 1px solid {t["recommended"]};
                border-radius: 12px;
                padding: 6px 11px;
                font-weight: 900;
            }}
            QLabel#RecommendationCount[complete="false"] {{
                color: {t["warning"]};
                background: {t["warning_soft"]};
                border-color: {t["warning"]};
            }}
            QFrame#RecommendationItem {{
                background: {t["recommended_soft"]};
                border: 1px solid {t["border_strong"]};
                border-left: 4px solid {t["recommended"]};
                border-radius: 10px;
            }}
            QFrame#RecommendationItem:hover {{ border-color: {t["recommended"]}; }}
            QLabel#RecommendationNumber {{
                color: {t["title"]};
                background: {t["recommended"]};
                border-radius: 9px;
                font-weight: 900;
            }}
            QLabel#RecommendationRole {{ color: {t["title"]}; font-weight: 900; }}
            QLabel#RecommendationTensor {{
                color: {t["recommended"]};
                font-family: Cascadia Mono, Consolas, Microsoft YaHei UI;
                font-size: 12px;
            }}
            QLabel#RecommendationWarning {{
                color: {t["warning"]};
                background: {t["warning_soft"]};
                border-radius: 8px;
                padding: 8px;
            }}
            QFrame#NodeToolbar {{
                background: {t["panel_alt"]};
                border: 1px solid {t["border"]};
                border-radius: 12px;
            }}
            QFrame#DependencyBanner {{
                background: {t["warning_soft"]};
                border: 1px solid {t["warning"]};
                border-radius: 12px;
            }}
            QFrame#MetricCard {{
                background: {t["input_alt"]};
                border: 1px solid {t["border"]};
                border-radius: 12px;
            }}
            QLabel#MetricName {{ color: {t["muted"]}; font-size: 11px; font-weight: 800; }}
            QLabel#MetricValue {{ color: {t["title"]}; font-size: 22px; font-weight: 900; }}
            QLabel#AnalysisSummary {{
                color: {t["text"]}; background: {t["info_soft"]}; border: 1px solid {t["info"]}; border-radius: 10px; padding: 10px;
            }}
            QFrame#FindingCard {{
                background: {t["input_alt"]}; border: 1px solid {t["border_strong"]}; border-left: 4px solid {t["info"]}; border-radius: 10px;
            }}
            QFrame#FindingCard[severity="high"] {{ border-left-color: {t["danger"]}; background: {t["danger_soft"]}; }}
            QFrame#FindingCard[severity="medium"] {{ border-left-color: {t["warning"]}; background: {t["warning_soft"]}; }}
            QFrame#FindingCard[severity="good"] {{ border-left-color: {t["success"]}; background: {t["success_soft"]}; }}
            QLabel#FindingTitle {{ color: {t["title"]}; font-size: 15px; font-weight: 900; }}
            QLabel#FindingDetail {{ color: {t["text"]}; }}
            QFrame#GalleryCard {{ background: {t["input_alt"]}; border: 1px solid {t["border"]}; border-radius: 10px; }}
            QTabWidget#AnalysisTabs::pane {{ border: 1px solid {t["border"]}; border-radius: 10px; background: {t["card"]}; }}
            QTabBar::tab {{ background: {t["panel_alt"]}; color: {t["muted"]}; padding: 9px 16px; border: 1px solid {t["border"]}; }}
            QTabBar::tab:selected {{ background: {t["primary_soft"]}; color: {t["title"]}; border-color: {t["primary"]}; }}
            QLabel#SectionLabel {{ color: {t["muted"]}; font-size: 11px; font-weight: 900; letter-spacing: 1px; }}
            QFrame#StatusCard, QFrame#QuickCard {{
                background: {t["card"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 18px;
            }}
            QFrame#Card:hover {{
                border-color: {t["border_strong"]};
            }}
            QFrame#DropCard {{
                background: {t["card_alt"]};
                border: 1px solid {t["primary"]};
            }}
            QFrame#StrategyCard, QFrame#DataCard, QFrame#OverviewCard, QFrame#HelpCard {{
                background: {t["card"]};
                border-color: {t["border_strong"]};
            }}
            QSplitter#PipelineSplitter::handle {{
                background: {t["border"]};
                width: 2px;
            }}
            QFrame#ActionBar {{
                background: {t["panel_alt"]};
                border-color: {t["border_strong"]};
            }}
            QGroupBox {{
                border: 1px solid {t["border"]};
                border-radius: 16px;
                margin-top: 12px;
                padding: 14px;
                background: {t["card"]};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 8px;
                color: {t["accent"]};
                background: transparent;
                font-weight: 800;
            }}
            QToolTip {{
                background: {t["panel_alt"]};
                color: {t["text"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 8px;
                padding: 7px;
            }}
            QScrollArea {{
                background: transparent;
                border: 0;
            }}
            QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QComboBox, QTableWidget {{
                background: {t["input"]};
                border: 1px solid {t["border"]};
                border-radius: 12px;
                padding: 8px;
                color: {t["text"]};
                selection-background-color: {t["selection"]};
                selection-color: {t["title"]};
            }}
            QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QComboBox:focus {{
                border: 2px solid {t["primary"]};
                background: {t["input_alt"]};
            }}
            QLineEdit[flash="true"], QPlainTextEdit[flash="true"], QComboBox[flash="true"] {{
                border: 2px solid {t["success"]};
                background: {t["success_soft"]};
            }}
            QLineEdit[dragActive="true"] {{
                border: 2px solid {t["primary"]};
                background: {t["primary_soft"]};
                color: {t["title"]};
            }}
            QPlainTextEdit, QTextEdit {{
                font-family: Consolas, Microsoft YaHei;
            }}
            QPlainTextEdit#ConsoleText {{
                background: {t["console"]};
                color: {t["console_text"]};
                border-color: {t["border_strong"]};
                font-family: Cascadia Mono, Consolas, Microsoft YaHei UI;
                font-size: 12px;
                line-height: 1.45;
            }}
            QDialog#FeatureSearchDialog {{
                background: {t["panel"]};
                border: 1px solid {t["border_strong"]};
            }}
            QLabel#SearchTitle {{
                color: {t["title"]};
                font-family: Bahnschrift, Microsoft YaHei UI;
                font-size: 22px;
                font-weight: 900;
            }}
            QLabel#SearchHint, QLabel#SearchEmpty {{ color: {t["muted"]}; }}
            QLineEdit#FeatureSearchInput {{ min-height: 28px; font-size: 14px; }}
            QListWidget#FeatureSearchResults {{
                background: {t["input"]};
                border: 1px solid {t["border"]};
                border-radius: 12px;
                padding: 6px;
            }}
            QListWidget#FeatureSearchResults::item {{
                border-radius: 9px;
                padding: 8px;
            }}
            QListWidget#FeatureSearchResults::item:selected {{
                background: {t["primary_soft"]};
                color: {t["title"]};
            }}
            QFrame#EmptyState {{
                background: {t["input"]};
                border: 1px dashed {t["border_strong"]};
                border-radius: 14px;
            }}
            QLabel#EmptyStateTitle {{ color: {t["title"]}; font-size: 16px; font-weight: 900; }}
            QLabel#EmptyStateDescription {{ color: {t["muted"]}; }}
            QFrame#SettingsNav {{
                background: {t["panel_alt"]};
                border: 1px solid {t["border"]};
                border-radius: 14px;
            }}
            QPushButton#SettingsNavButton {{
                background: transparent;
                border-color: transparent;
                color: {t["muted"]};
            }}
            QPushButton#SettingsNavButton:hover {{
                background: {t["primary_soft"]};
                border-color: {t["primary"]};
                color: {t["title"]};
            }}
            QPlainTextEdit#DetailText {{
                background: {t["input_alt"]};
                border-color: {t["border_strong"]};
            }}
            QComboBox QAbstractItemView {{
                background: {t["card"]};
                color: {t["text"]};
                border: 1px solid {t["border"]};
                selection-background-color: {t["primary"]};
            }}
            QComboBox::drop-down {{
                border: 0;
                width: 26px;
            }}
            QPushButton {{
                background: {t["card_alt"]};
                border: 1px solid {t["border_strong"]};
                border-radius: 12px;
                padding: 9px 13px;
                color: {t["text"]};
                font-weight: 700;
                min-height: 20px;
            }}
            QPushButton:hover {{
                background: {t["primary_soft"]};
                border-color: {t["primary"]};
                color: {t["title"]};
            }}
            QPushButton:pressed {{
                background: {t["primary"]};
                color: #ffffff;
            }}
            QPushButton:disabled {{
                background: {t["panel"]};
                color: {t["disabled"]};
                border-color: {t["border"]};
            }}
            QPushButton#PrimaryButton {{
                background: {t["primary"]};
                border-color: {t["primary_hover"]};
                color: #ffffff;
                font-size: 14px;
                font-weight: 900;
                padding: 11px 18px;
            }}
            QPushButton#PrimaryButton:hover {{
                background: {t["primary_hover"]};
            }}
            QPushButton#CompactButton {{
                min-height: 18px;
                padding: 6px 10px;
                background: {t["surface_raised"]};
            }}
            QPushButton[tone="danger"] {{
                color: {t["danger"]};
                border-color: {t["danger"]};
                background: {t["danger_soft"]};
            }}
            QPushButton[tone="danger"]:hover {{
                color: #ffffff;
                background: {t["danger"]};
            }}
            QPushButton#QuickButton {{
                text-align: left;
                background: {t["input"]};
            }}
            QPushButton#GhostButton {{
                background: transparent;
                color: {t["accent"]};
                border-color: {t["border"]};
            }}
            QPushButton#NavButton {{
                text-align: left;
                background: transparent;
                border: 1px solid transparent;
                border-radius: 12px;
                padding: 8px 10px;
                color: {t["muted"]};
                font-weight: 700;
                min-height: 38px;
            }}
            QPushButton#NavButton:hover {{
                background: {t["card_alt"]};
                border-color: {t["border"]};
                color: {t["title"]};
            }}
            QPushButton#NavButton:checked {{
                background: {t["primary"]};
                border-color: {t["primary_hover"]};
                color: #ffffff;
            }}
            QProgressBar {{
                border: 1px solid {t["border_strong"]};
                border-radius: 10px;
                background: {t["input"]};
                color: {t["text"]};
                text-align: center;
                height: 20px;
            }}
            QProgressBar::chunk {{
                background: {t["primary"]};
                border-radius: 10px;
            }}
            QProgressBar[tone="success"]::chunk {{
                background: {t["success"]};
            }}
            QProgressBar[tone="error"]::chunk {{
                background: {t["danger"]};
            }}
            QTableWidget {{
                alternate-background-color: {t["table_alt"]};
                gridline-color: {t["border"]};
            }}
            QTableWidget::item {{
                padding: 6px;
                border-bottom: 1px solid {t["border"]};
            }}
            QTableWidget::item:selected {{
                background: {t["selection"]};
                color: {t["title"]};
            }}
            QHeaderView::section {{
                background: {t["card_alt"]};
                color: {t["text"]};
                border: 0;
                border-bottom: 1px solid {t["border_strong"]};
                padding: 8px;
                font-weight: 800;
            }}
            QScrollBar:vertical {{
                background: {t["bg_alt"]};
                width: 12px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {t["border_strong"]};
                border-radius: 6px;
                min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {t["primary"]};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            QScrollBar:horizontal {{
                background: {t["bg_alt"]};
                height: 12px;
                margin: 0;
            }}
            QScrollBar::handle:horizontal {{
                background: {t["border_strong"]};
                border-radius: 6px;
                min-width: 28px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background: {t["primary"]};
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                width: 0;
            }}
            QStatusBar {{
                background: {t["input"]};
                color: {t["muted"]};
                border-top: 1px solid {t["border"]};
            }}
        """)
        if hasattr(self, "current_onnx_info") and self.current_onnx_info is not None and hasattr(self, "node_table"):
            self._refresh_node_table()


    def _sync_theme_combos(self, mode: str) -> None:
        for combo_name in ["theme_combo", "settings_theme_combo"]:
            combo = getattr(self, combo_name, None)
            if combo is None:
                continue
            index = combo.findData(mode)
            if index >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)

    def _set_theme_mode(self, mode: str | None, save: bool = True) -> None:
        if mode not in {"night", "day"}:
            mode = "night"
        if getattr(self.settings, "theme_mode", "night") == mode:
            self._sync_theme_combos(mode)
            return
        self.settings.theme_mode = mode
        self._sync_theme_combos(mode)
        self._apply_design_system()
        if save:
            save_settings(self.settings, self.settings_path)
            self.service.settings = self.settings
            self.training_service.settings = self.settings
            self._show_toast("已切换为深夜模式" if mode == "night" else "已切换为白天模式")


    def _refresh_widget_style(self, widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def _set_widget_tone(self, widget: QWidget, tone: str) -> None:
        widget.setProperty("tone", tone)
        self._refresh_widget_style(widget)

    def _stage_tone(self, stage: str) -> str:
        if any(word in stage for word in ["失败", "错误", "异常", "未通过"]):
            return "error"
        if any(word in stage for word in ["完成", "通过", "就绪"]):
            return "success"
        if any(word in stage for word in ["中", "正在", "解析", "训练", "转换"]):
            return "busy"
        return "info"

    def _toast_tone(self, message: str) -> str:
        if any(word in message for word in ["失败", "错误", "无法", "未通过"]):
            return "error"
        if any(word in message for word in ["警告", "风险", "注意"]):
            return "warning"
        if any(word in message for word in ["完成", "已", "通过", "成功"]):
            return "success"
        return "info"

    def _set_stage(self, stage: str) -> None:
        if hasattr(self, "stage_label"):
            self.stage_label.setText(stage)
            self._set_widget_tone(self.stage_label, self._stage_tone(stage))
        if hasattr(self, "home_page"):
            model_text = self.model_path_edit.text().strip() if hasattr(self, "model_path_edit") else ""
            device = self.device_combo.currentText() if hasattr(self, "device_combo") else "-"
            self.home_page.update_summary(Path(model_text).name if model_text else "未选择", stage, device)
        self.statusBar().showMessage(stage)
        self._refresh_status_card()

    def _refresh_status_card(self) -> None:
        model_text = self.model_path_edit.text().strip() if hasattr(self, "model_path_edit") else ""
        model_name = Path(model_text).name if model_text else "未选择"
        if hasattr(self, "model_badge"):
            self.model_badge.setText(f"模型：{model_name}")
        yolo_text = self.yolo_combo.currentText() if hasattr(self, "yolo_combo") else "-"
        device_text = self.device_combo.currentText() if hasattr(self, "device_combo") else "-"
        if hasattr(self, "yolo_badge"):
            self.yolo_badge.setText(f"YOLO：{yolo_text or '-'}")
        if hasattr(self, "device_badge"):
            self.device_badge.setText(f"设备：{device_text or '-'}")
        if hasattr(self, "top_yolo_chip"):
            self.top_yolo_chip.setText(f"YOLO：{yolo_text or '-'}")
        if hasattr(self, "top_device_chip"):
            self.top_device_chip.setText(f"设备：{device_text or '-'}")
        if hasattr(self, "home_page"):
            stage = self.stage_label.text() if hasattr(self, "stage_label") else "就绪"
            self.home_page.update_summary(model_name, stage, device_text or "-")
        if hasattr(self, "device_combo"):
            device = self.device_combo.currentText()
            if device == "MaixCAM2" and hasattr(self, "maixcam2_backend_combo"):
                backend = self.maixcam2_backend_combo.currentText()
                container = self.maixcam2_container_edit.text().strip() if hasattr(self, "maixcam2_container_edit") else ""
            elif hasattr(self, "maixcam_backend_combo"):
                backend = self.maixcam_backend_combo.currentText()
                container = self.maixcam_container_edit.text().strip() if hasattr(self, "maixcam_container_edit") else ""
            else:
                backend = "auto"
                container = ""
            suffix = f" / {container}" if backend == "docker" and container else ""
            if hasattr(self, "backend_badge"):
                self.backend_badge.setText(f"后端：{backend}{suffix}")
            if hasattr(self, "top_backend_chip"):
                backend_text = f"后端：{backend}{suffix}"
                self.top_backend_chip.setText(backend_text)
                self.top_backend_chip.setToolTip(backend_text)
                self.top_backend_chip.setAccessibleName(backend_text)
        self._apply_responsive_text(self.width())

    def _apply_responsive_text(self, width: int) -> None:
        compact = width < 1400
        if hasattr(self, "workspace_label"):
            self.workspace_label.setText("WORKSPACE" if compact else "MAIX YOLO · DEPLOYMENT WORKSPACE")
        if hasattr(self, "search_button"):
            self.search_button.setText("查找功能" if compact else "查找功能   Ctrl+K")
        if hasattr(self, "help_button"):
            self.help_button.setText("指南" if compact else "使用指南  F1")
        if hasattr(self, "nav_title"):
            self.nav_title.setText("Maix\nYOLO")
        if hasattr(self, "nav_subtitle"):
            self.nav_subtitle.setText("MODEL TOOLS" if compact else "CONVERSION\nCONSOLE")
        for button in getattr(self, "nav_buttons", []):
            title = button.property("compactTitle") if compact else button.property("fullTitle")
            button.setText(str(title))
        if hasattr(self, "top_device_chip") and hasattr(self, "device_combo"):
            device = self.device_combo.currentText() or "-"
            full = f"设备：{device}"
            self.top_device_chip.setToolTip(full)
            self.top_device_chip.setAccessibleName(full)
            self.top_device_chip.setText(device if compact else full)
        if hasattr(self, "top_yolo_chip") and hasattr(self, "yolo_combo"):
            yolo = self.yolo_combo.currentText() or "-"
            full = f"YOLO：{yolo}"
            self.top_yolo_chip.setToolTip(full)
            self.top_yolo_chip.setAccessibleName(full)
            self.top_yolo_chip.setText(yolo if compact else full)
        if hasattr(self, "top_backend_chip"):
            full = self.top_backend_chip.toolTip() or self.top_backend_chip.text()
            if not compact:
                self.top_backend_chip.setText(full)
            else:
                backend = full.removeprefix("后端：").split(" / ", 1)[0]
                self.top_backend_chip.setText(backend)

    def _set_progress_busy(self, text: str) -> None:
        if hasattr(self, "progress_bar"):
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(text)
            self._set_widget_tone(self.progress_bar, "busy")
            self.progress_bar.setVisible(True)

    def _finish_progress(self, text: str) -> None:
        if hasattr(self, "progress_bar"):
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_bar.setFormat(text)
            self._set_widget_tone(self.progress_bar, self._stage_tone(text))
            self.progress_bar.setVisible(True)
            self._hide_progress_later()

    def _hide_progress_later(self, timeout_ms: int = 1200) -> None:
        if hasattr(self, "progress_bar"):
            QTimer.singleShot(timeout_ms, lambda: self.progress_bar.setVisible(False))

    def _set_parse_busy(self, busy: bool) -> None:
        for btn in getattr(self, "action_buttons", []):
            btn.setEnabled(not busy)

    def _show_toast(self, message: str, timeout_ms: int = 2600, tone: str | None = None) -> None:
        if hasattr(self, "toast_label"):
            self._set_widget_tone(self.toast_label, tone or self._toast_tone(message))
            self.toast_label.setText(message)
            self.toast_label.setVisible(True)
            QTimer.singleShot(timeout_ms, lambda: self.toast_label.setVisible(False))
        self.statusBar().showMessage(message)

    def _flash_widget(self, widget) -> None:
        widget.setProperty("flash", True)
        self._refresh_widget_style(widget)

        def clear_flash() -> None:
            widget.setProperty("flash", False)
            self._refresh_widget_style(widget)

        QTimer.singleShot(700, clear_flash)

    def _set_busy(self, busy: bool) -> None:
        for btn in getattr(self, "action_buttons", []):
            btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        elif QApplication.overrideCursor() is not None:
            QApplication.restoreOverrideCursor()

    def _refresh_envs(self, select_name: str | None = None) -> None:
        if not hasattr(self, "conda_env_combo"):
            return
        current = select_name or self.conda_env_combo.currentText() or self.settings.conda_env
        self.conda_env_combo.blockSignals(True)
        self.conda_env_combo.clear()
        self._env_python_map = {}
        for env in list_conda_envs():
            self.conda_env_combo.addItem(env.name)
            self._env_python_map[env.name] = env.python
        if self.conda_env_combo.count() == 0:
            for name in self.settings.available_conda_envs:
                self.conda_env_combo.addItem(name)
        idx = self.conda_env_combo.findText(current)
        if idx >= 0:
            self.conda_env_combo.setCurrentIndex(idx)
        self.conda_env_combo.blockSignals(False)
        if not getattr(self, "_env_signal_connected", False):
            self.conda_env_combo.currentTextChanged.connect(self._on_env_changed)
            self._env_signal_connected = True
        self._on_env_changed(self.conda_env_combo.currentText())
        self._show_toast("Conda 环境列表已刷新")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        compact_height = event.size().height() < 800
        for button in getattr(self, "nav_buttons", []):
            button.setMinimumHeight(36 if compact_height else 44)
        if hasattr(self, "context_panel"):
            self.context_panel.apply_window_width(event.size().width())
        if hasattr(self, "nav_panel"):
            self.nav_panel.setFixedWidth(176 if event.size().width() < 1280 else 218)
        QTimer.singleShot(0, self._apply_workspace_responsiveness)
        if hasattr(self, "wrapped_label_controller"):
            self.wrapped_label_controller.refresh_all()

    def _apply_workspace_responsiveness(self) -> None:
        if not hasattr(self, "workspace"):
            return
        width = self.workspace.width()
        height = self.workspace.height()
        if hasattr(self, "pipeline_splitter"):
            orientation = Qt.Orientation.Vertical if width < 1240 else Qt.Orientation.Horizontal
            self.pipeline_splitter.setOrientation(orientation)
        if hasattr(self, "home_page"):
            self.home_page.apply_viewport_size(self.home_page.viewport().width(), self.home_page.viewport().height())
        if hasattr(self, "nodes_page"):
            self.nodes_page.apply_viewport_size(width, height)
        self._apply_responsive_text(width)
        if hasattr(self, "wrapped_label_controller"):
            self.wrapped_label_controller.refresh_all()

    def _on_env_changed(self, name: str) -> None:
        self.conda_env_edit.setText(name)
        py = getattr(self, "_env_python_map", {}).get(name)
        if py:
            self.python_executable_edit.setText(py)

    def _browse_python_executable(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 python.exe", "", "Python (python.exe);;All files (*.*)")
        if path:
            self.python_executable_edit.setText(path)
            self._show_toast("已选择 Python 解释器")

    def _test_selected_environment(self) -> None:
        snapshot = self.environment_canonical_snapshot or self.environment_state.snapshot
        if snapshot is None:
            self._refresh_environment_state()
            self._show_toast("正在后台执行统一环境检测，请稍候再查看诊断")
            return
        lines = ["统一环境快照", f"探测时间：{snapshot.probed_at}", f"探测 ID：{snapshot.probe_id}", ""]
        for role, details in snapshot.roles.items():
            if not isinstance(details, dict):
                continue
            lines.append(f"{role} Python：{details.get('executable') or '未配置'}")
            modules = details.get("modules") if isinstance(details.get("modules"), dict) else {}
            for group, items in (modules.get("groups", {}) if isinstance(modules, dict) else {}).items():
                missing = [name for name, value in items.items() if not value.get("available")]
                lines.append(f"  {group}: {'可用' if not missing else '缺少 ' + ', '.join(missing)}")
        lines += ["", "阶段能力:"]
        lines.extend(f"  {name}: {state}" for name, state in snapshot.stages.items())
        lines += ["", "说明:", "  模块缺失表示当前所选 Python 无法导入该模块；与 Windows PATH 或 Docker 无关。", "", "Docker 工具链（按能力发现）："]
        lines.extend(
            f"  {device}: {status.get('state', 'probe_failed')} · {status.get('version') or '版本未知'} · "
            f"{status.get('container') or '未发现'} · {status.get('detail', '')}"
            for device, status in snapshot.toolchains.items()
        )
        self.command_preview_text.setPlainText("\n".join(lines))
        self._switch_workspace_page(4)
        self._show_toast("环境自检完成")

    def _toggle_advanced_defaults(self) -> None:
        show = self.advanced_toggle.isChecked() if hasattr(self, "advanced_toggle") else True
        if hasattr(self, "template_group"):
            self.template_group.setVisible(show)


    def _restore_default_templates(self) -> None:
        self.pt_yolov5_template.setPlainText(DEFAULT_PT_EXPORT_YOLOV5)
        self.pt_ultra_template.setPlainText(DEFAULT_PT_EXPORT_ULTRALYTICS)
        self.train_yolov5_template.setPlainText(DEFAULT_TRAIN_YOLOV5)
        self.train_ultra_template.setPlainText(DEFAULT_TRAIN_ULTRALYTICS)
        self.maixcam_template.setPlainText(DEFAULT_MAIXCAM_TEMPLATE)
        self.maixcam2_template.setPlainText(DEFAULT_MAIXCAM2_TEMPLATE)
        self.maixcam_docker_template.setPlainText(DEFAULT_MAIXCAM_DOCKER_TEMPLATE)
        self.maixcam2_docker_template.setPlainText(DEFAULT_MAIXCAM2_DOCKER_TEMPLATE)
        self._show_toast("已恢复文档默认模板")
    def _load_settings_into_ui(self) -> None:
        s = self.settings
        self._sync_theme_combos(s.theme_mode)
        self._apply_design_system()
        self.width_spin.setValue(s.default_input_width); self.height_spin.setValue(s.default_input_height)
        self.calib_count_spin.setValue(s.default_calib_count); self.test_image_edit.setText(s.default_test_image)
        self.labels_edit.setPlainText(s.default_labels); self._refresh_envs(select_name=s.conda_env); self.conda_env_edit.setText(s.conda_env); self.python_executable_edit.setText(s.python_executable)
        self.yolov5_export_edit.setText(s.yolov5_export_py); self.yolov5_train_edit.setText(s.yolov5_train_py); self.output_dir_edit.setText(s.output_dir)
        self.data_root_edit.setText(str(self.storage_layout.root)); self._refresh_storage_summary()
        self.output_mode_combo.setCurrentIndex(max(0, self.output_mode_combo.findData(s.output_mode)))
        self.workspace_directory_edit.setText(s.workspace_directory_name)
        self.maixcam_backend_combo.setCurrentText(s.maixcam_backend); self.maixcam_container_edit.setText(s.maixcam_docker_container)
        self.maixcam2_backend_combo.setCurrentText(s.maixcam2_backend); self.maixcam2_container_edit.setText(s.maixcam2_docker_container)
        self.mean_edit.setText(s.default_mean); self.scale_edit.setText(s.default_scale); self.anchors_edit.setText(s.yolov5_anchors)
        self.pt_yolov5_template.setPlainText(s.templates.pt_export_yolov5)
        self.pt_ultra_template.setPlainText(s.templates.pt_export_ultralytics)
        self.train_yolov5_template.setPlainText(s.templates.train_yolov5)
        self.train_ultra_template.setPlainText(s.templates.train_ultralytics)
        self.train_imgsz_spin.setValue(s.default_train_imgsz)
        self.train_epochs_spin.setValue(s.default_train_epochs)
        self.train_batch_spin.setValue(s.default_train_batch)
        self.train_device_edit.setText(s.default_train_device)
        self.train_workers_spin.setValue(s.default_train_workers)
        self.train_patience_spin.setValue(s.default_train_patience)
        self.yolo_mirror_edit.setText(s.yolo_download_mirror_template)
        self._toggle_yolo_download_advanced(False)
        self.train_project_edit.setText(str(Path(s.output_dir) / "runs" / "detect"))
        self.train_name_edit.setText("train")
        if s.preferred_device and self.device_combo.findText(s.preferred_device) >= 0:
            self.device_combo.setCurrentText(s.preferred_device)
        self._apply_device_preset(self.device_combo.currentText(), force=False)
        self.maixcam_template.setPlainText(s.templates.maixcam); self.maixcam2_template.setPlainText(s.templates.maixcam2)
        self.maixcam_docker_template.setPlainText(s.templates.maixcam_docker); self.maixcam2_docker_template.setPlainText(s.templates.maixcam2_docker)
        self._toggle_advanced_defaults()
        self._refresh_status_card()
        self._refresh_docker_safety_status()
        self._toggle_output_mode()
        self._refresh_workspace_previews()
        self._refresh_pretrained_status()
        self._refresh_epoch_advice()


    def _set_input_size(self, width: int, height: int) -> None:
        self.width_spin.setValue(width)
        self.height_spin.setValue(height)

    def _refresh_workspace_previews(self, *_args) -> None:
        mode = self.output_mode_combo.currentData() if hasattr(self, "output_mode_combo") else self.settings.output_mode
        if mode == "custom":
            if hasattr(self, "workspace_preview_label"):
                self.workspace_preview_label.setText(f"转换输出：{self.output_dir_edit.text().strip() or self.settings.output_dir}")
            if hasattr(self, "train_workspace_preview_label"):
                self.train_workspace_preview_label.setText(f"训练输出：{self.train_project_edit.text().strip()}/{self.train_name_edit.text().strip()}")
            return
        manager = WorkspaceManager(
            self.workspace_directory_edit.text().strip() if hasattr(self, "workspace_directory_edit") and self.workspace_directory_edit.text().strip() else self.settings.workspace_directory_name,
            Path(self.settings.workspace_root_dir),
        )
        model_text = self.model_path_edit.text().strip() if hasattr(self, "model_path_edit") else "model.onnx"
        if model_text and hasattr(self, "workspace_preview_label"):
            path = manager.preview_conversion(model_text, self.device_combo.currentText(), self.yolo_combo.currentText())
            self.workspace_preview_label.setText(f"下一次转换输出：{path}")
        train_model = self.train_model_edit.text().strip() if hasattr(self, "train_model_edit") else ""
        if train_model and hasattr(self, "train_workspace_preview_label"):
            data_text = self.train_data_edit.text().strip()
            fallback = Path(data_text).parent if data_text else Path.cwd()
            path = manager.preview_training(train_model, self.train_yolo_combo.currentText(), fallback)
            self.train_workspace_preview_label.setText(f"下一次训练输出：{path}")

    def _toggle_output_mode(self, *_args) -> None:
        custom = hasattr(self, "output_mode_combo") and self.output_mode_combo.currentData() == "custom"
        if hasattr(self, "output_dir_edit"): self.output_dir_edit.setEnabled(custom)
        if hasattr(self, "workspace_directory_edit"): self.workspace_directory_edit.setEnabled(not custom)
        if hasattr(self, "train_project_edit"): self.train_project_edit.setEnabled(custom)
        if hasattr(self, "train_name_edit"): self.train_name_edit.setEnabled(custom)
        self._refresh_workspace_previews()

    def _apply_device_preset(self, device: str, force: bool = True) -> None:
        if not hasattr(self, "width_spin"):
            return
        if device == "MaixCAM2":
            if force:
                self._set_input_size(self.settings.maixcam2_input_width, self.settings.maixcam2_input_height)
            if hasattr(self, "device_hint_label"):
                self.device_hint_label.setText("MaixCAM2 文档常用 640x480，也可选 320x240 提速；将生成 NPU/VNPU 双 axmodel。YOLO 导出尺寸会按 stride=32 自动对齐，最终以 ONNX 实际输入 shape 为准。")
        else:
            if force:
                self._set_input_size(self.settings.maixcam_input_width, self.settings.maixcam_input_height)
            if hasattr(self, "device_hint_label"):
                self.device_hint_label.setText("MaixCAM 文档常用 320x224；YOLOv5 导出 --img 参数为高在前、宽在后。YOLO 导出尺寸会按 stride=32 自动对齐，最终以 ONNX 实际输入 shape 为准。")
        self._refresh_status_card()

    def _refresh_docker_safety_status(self) -> None:
        if not hasattr(self, "docker_safety_text"):
            return
        maixcam_workdir = f"{self.settings.maixcam_docker_workdir.rstrip('/')}/maix_yolo_converter"
        maixcam2_workdir = f"{self.settings.maixcam2_docker_workdir.rstrip('/')}/maix_yolo_converter"
        lines = [
            "Docker 安全工作区:",
            f"  MaixCAM 容器: {self.maixcam_container_edit.text().strip() if hasattr(self, 'maixcam_container_edit') else self.settings.maixcam_docker_container}",
            f"  MaixCAM 工作目录: {maixcam_workdir}",
            f"  MaixCAM2 容器: {self.maixcam2_container_edit.text().strip() if hasattr(self, 'maixcam2_container_edit') else self.settings.maixcam2_docker_container}",
            f"  MaixCAM2 工作目录: {maixcam2_workdir}",
            "",
            "安全策略:",
            "  禁止清理 /、/workspace、/workspace/data",
            "  只允许清理 maix_yolo_converter 子目录",
        ]
        for workdir in [maixcam_workdir, maixcam2_workdir]:
            try:
                assert_safe_docker_workdir(workdir)
            except Exception as exc:
                lines.append(f"  风险: {exc}")
            else:
                lines.append(f"  OK: {workdir}")
        self.docker_safety_text.setPlainText("\n".join(lines))

    def _save_settings_from_ui(self) -> None:
        try:
            self._save_settings_from_ui_no_popup()
        except StoragePolicyError as exc:
            QMessageBox.warning(self, "存储路径被阻止", str(exc))
            return
        self._refresh_analysis_dependencies()
        self._refresh_workspace_previews()
        QMessageBox.information(self, "已保存", f"配置已保存到 {self.settings_path}")

    def _open_data_root(self) -> None:
        self.storage_layout.ensure()
        os.startfile(self.storage_layout.root)  # type: ignore[attr-defined]

    def _refresh_storage_summary(self, force: bool = False) -> None:
        cache_path = self.storage_layout.config / "storage_summary.json"
        if not force:
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                if time.time() - float(payload["generated_at"]) < 1800:
                    summaries = tuple(
                        StorageUsageSummary(**payload[name])
                        for name in ("managed", "legacy", "docker")
                    )
                    self._set_storage_summary_text(*summaries)
                    return
            except (OSError, ValueError, TypeError, KeyError):
                pass

        if getattr(self, "storage_summary_thread", None) is not None:
            return
        self.storage_summary_label.setText("存储占用正在后台统计，不影响其他操作……")
        roots = (
            self.storage_layout.root,
            self.storage_layout.project_root / "outputs",
            self.storage_layout.project_root / "docker_workspace",
        )
        self.storage_summary_thread = QThread(self)
        self.storage_summary_worker = StorageSummaryWorker(roots)
        self.storage_summary_worker.moveToThread(self.storage_summary_thread)
        self.storage_summary_thread.started.connect(self.storage_summary_worker.run)
        self.storage_summary_worker.finished.connect(self._storage_summary_ready)
        self.storage_summary_worker.failed.connect(self._storage_summary_failed)
        self.storage_summary_worker.finished.connect(self.storage_summary_thread.quit)
        self.storage_summary_worker.failed.connect(self.storage_summary_thread.quit)
        self.storage_summary_thread.finished.connect(self._storage_summary_thread_finished)
        self.storage_summary_thread.finished.connect(self.storage_summary_thread.deleteLater)
        self.storage_summary_thread.start()

    def _storage_summary_ready(self, summaries: object) -> None:
        managed, legacy, docker = summaries
        self._set_storage_summary_text(managed, legacy, docker)
        cache_path = self.storage_layout.config / "storage_summary.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": time.time(),
            "managed": managed.__dict__,
            "legacy": legacy.__dict__,
            "docker": docker.__dict__,
        }
        temporary_path = cache_path.with_suffix(".tmp")
        try:
            temporary_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_path, cache_path)
        except OSError:
            temporary_path.unlink(missing_ok=True)

    def _set_storage_summary_text(
        self,
        managed: StorageUsageSummary,
        legacy: StorageUsageSummary,
        docker: StorageUsageSummary,
    ) -> None:
        logical_note = ""
        if managed.logical_bytes != managed.unique_bytes:
            logical_note = f"（逻辑文件 {format_bytes(managed.logical_bytes)}）"
        self.storage_summary_label.setText(
            f"统一目录实际约 {format_bytes(managed.unique_bytes)}{logical_note}，{managed.file_count} 个文件；"
            f"旧成果 {format_bytes(legacy.unique_bytes)}，Docker 暂存 {format_bytes(docker.unique_bytes)}。"
            "应用管理的数据不会写入 C 盘。"
        )

    def _storage_summary_failed(self, message: str) -> None:
        self.storage_summary_label.setText(f"存储占用统计失败：{message}")

    def _storage_summary_thread_finished(self) -> None:
        self.storage_summary_thread = None
        self.storage_summary_worker = None

    def _open_cleanup_dialog(self) -> None:
        if self._has_running_tasks():
            QMessageBox.warning(self, "暂时不能清理", "训练、转换、导出、模型下载或其他清理任务正在运行。")
            return
        self.cleanup_dialog = StorageCleanupDialog(self)
        self.cleanup_dialog.cancelRequested.connect(self._cancel_storage_cleanup)
        self.cleanup_dialog.startRequested.connect(self._start_storage_cleanup)
        self.cleanup_dialog.openDataRootRequested.connect(self._open_data_root)
        self.cleanup_dialog.openReportRequested.connect(self._open_cleanup_report)
        self.cleanup_dialog.show()
        self.cleanup_cache_btn.setEnabled(False)
        self.cleanup_thread = QThread(self)
        worker = StorageCleanupScanWorker(self.cleanup_service)
        self.cleanup_worker = worker
        worker.moveToThread(self.cleanup_thread)
        self.cleanup_thread.started.connect(worker.run)
        worker.finished.connect(self._storage_cleanup_scanned)
        worker.finished.connect(self.cleanup_thread.quit)
        worker.failed.connect(self._storage_cleanup_failed)
        worker.failed.connect(self.cleanup_thread.quit)
        self.cleanup_thread.finished.connect(self._storage_cleanup_thread_finished)
        self.cleanup_thread.start()

    def _storage_cleanup_scanned(self, plan) -> None:
        if self.cleanup_dialog is not None:
            self.cleanup_dialog.set_plan(plan)

    def _start_storage_cleanup(self, selected_items: list[str]) -> None:
        if self.cleanup_thread is not None and self.cleanup_thread.isRunning():
            QMessageBox.warning(self, "请稍候", "缓存扫描尚未结束。")
            return
        if self.cleanup_dialog is None or self.cleanup_dialog.plan is None:
            return
        self.cleanup_cache_btn.setEnabled(False)
        self.cleanup_thread = QThread(self)
        worker = StorageCleanupWorker(self.cleanup_service, self.cleanup_dialog.plan, selected_items)
        self.cleanup_worker = worker
        worker.moveToThread(self.cleanup_thread)
        self.cleanup_thread.started.connect(worker.run)
        worker.progress.connect(self.cleanup_dialog.set_progress)
        worker.finished.connect(self._storage_cleanup_finished)
        worker.finished.connect(self.cleanup_thread.quit)
        worker.failed.connect(self._storage_cleanup_failed)
        worker.failed.connect(self.cleanup_thread.quit)
        self.cleanup_thread.finished.connect(self._storage_cleanup_thread_finished)
        self.cleanup_thread.start()

    def _storage_cleanup_finished(self, result) -> None:
        if self.cleanup_dialog is not None:
            self.cleanup_dialog.set_result(result)
        self._refresh_storage_summary(force=True)
        self._show_toast(f"缓存清理完成，释放 {format_bytes(result.released_bytes)}", tone="success")

    def _storage_cleanup_failed(self, message: str) -> None:
        if self.cleanup_dialog is not None:
            self.cleanup_dialog.set_error(message)
        self._show_toast(f"缓存清理失败：{message}", tone="danger")

    def _storage_cleanup_thread_finished(self) -> None:
        self.cleanup_thread = None
        self.cleanup_worker = None
        if hasattr(self, "cleanup_cache_btn"):
            self.cleanup_cache_btn.setEnabled(True)
        if self._close_when_idle:
            self._close_if_idle()

    def _cancel_storage_cleanup(self) -> None:
        if self.cleanup_worker is not None:
            self.cleanup_worker.cancel()
        elif self.cleanup_dialog is not None:
            self.cleanup_dialog.accept()

    def _open_cleanup_report(self, path: str) -> None:
        report = Path(path)
        if report.is_file():
            os.startfile(report)  # type: ignore[attr-defined]

    def _save_settings_from_ui_no_popup(self) -> None:
        s = self.settings
        s.conda_env = self.conda_env_combo.currentText().strip() or self.conda_env_edit.text().strip() or s.conda_env
        s.python_executable = self.python_executable_edit.text().strip() or s.python_executable
        s.available_conda_envs = [self.conda_env_combo.itemText(i) for i in range(self.conda_env_combo.count())]
        s.preferred_device = self.device_combo.currentText()
        s.yolov5_export_py = self.yolov5_export_edit.text().strip() or s.yolov5_export_py
        s.yolov5_train_py = self.yolov5_train_edit.text().strip() or s.yolov5_train_py
        s.data_root = str(self.storage_layout.root)
        s.output_dir = str(self.storage_policy.assert_write_path(self.output_dir_edit.text().strip() or s.output_dir, "默认输出目录"))
        s.yolo_model_cache_dir = str(self.storage_policy.assert_write_path(s.yolo_model_cache_dir, "YOLO 模型缓存"))
        s.annotation_cache_dir = str(self.storage_policy.assert_write_path(s.annotation_cache_dir, "自动标注模型缓存"))
        s.workspace_root_dir = str(self.storage_policy.assert_write_path(s.workspace_root_dir, "训练与转换工作区"))
        s.output_mode = self.output_mode_combo.currentData() or "model_workspace"
        s.workspace_directory_name = self.workspace_directory_edit.text().strip() or "maix_yolo_workspace"
        s.maixcam_backend = self.maixcam_backend_combo.currentText()
        s.maixcam_docker_container = self.maixcam_container_edit.text().strip() or s.maixcam_docker_container
        s.maixcam2_backend = self.maixcam2_backend_combo.currentText()
        s.maixcam2_docker_container = self.maixcam2_container_edit.text().strip() or s.maixcam2_docker_container
        s.default_train_imgsz = self.train_imgsz_spin.value()
        s.default_train_epochs = self.train_epochs_spin.value()
        s.default_train_batch = self.train_batch_spin.value()
        s.default_train_device = self.train_device_edit.text().strip() or s.default_train_device
        s.default_train_workers = self.train_workers_spin.value()
        s.default_train_patience = self.train_patience_spin.value()
        s.yolo_download_mirror_template = self.yolo_mirror_edit.text().strip()
        self.pretrained_manager.settings = s
        s.default_input_width = self.width_spin.value(); s.default_input_height = self.height_spin.value()
        if self.device_combo.currentText() == "MaixCAM2":
            s.maixcam2_input_width = self.width_spin.value(); s.maixcam2_input_height = self.height_spin.value()
        else:
            s.maixcam_input_width = self.width_spin.value(); s.maixcam_input_height = self.height_spin.value()
        s.default_mean = self.mean_edit.text().strip() or s.default_mean
        s.default_scale = self.scale_edit.text().strip() or s.default_scale
        s.default_calib_count = self.calib_count_spin.value()
        s.default_test_image = self.test_image_edit.text().strip() or s.default_test_image
        s.default_labels = self.labels_edit.toPlainText().strip() or s.default_labels
        s.yolov5_anchors = self.anchors_edit.text().strip() or s.yolov5_anchors
        s.templates.pt_export_yolov5 = self.pt_yolov5_template.toPlainText().strip()
        s.templates.pt_export_ultralytics = self.pt_ultra_template.toPlainText().strip()
        s.templates.train_yolov5 = self.train_yolov5_template.toPlainText().strip()
        s.templates.train_ultralytics = self.train_ultra_template.toPlainText().strip()
        s.templates.maixcam = self.maixcam_template.toPlainText().strip()
        s.templates.maixcam2 = self.maixcam2_template.toPlainText().strip()
        s.templates.maixcam_docker = self.maixcam_docker_template.toPlainText().strip()
        s.templates.maixcam2_docker = self.maixcam2_docker_template.toPlainText().strip()
        if hasattr(self, "annotation_page"):
            self.annotation_page.apply_settings_to_model(save=False)
        save_settings(s, self.settings_path); self.service.settings = s; self.training_service.settings = s
        self.pretrained_manager.settings = s; self.pretrained_manager.cache_dir = Path(s.yolo_model_cache_dir)
        self.history_registry.add_root(Path(s.output_dir))

    def _annotation_dataset_ready(self, data_yaml: str) -> None:
        if hasattr(self, "train_data_edit"):
            self.train_data_edit.setText(data_yaml)
        self._show_toast(f"数据集已生成：{data_yaml}")

    def _annotation_train_requested(self, data_yaml: str) -> None:
        self._annotation_dataset_ready(data_yaml)
        self._switch_workspace_page(PageId.TRAINING)
        self.train_data_edit.setFocus()
        self._show_toast("已回填 data.yaml，请确认训练模型与参数")

    def _history_use_dataset(self, data_yaml: str) -> None:
        self._annotation_train_requested(data_yaml)

    def _history_expand_dataset(self, record: HistoryRecord) -> None:
        self._open_dataset_merge_dialog(record)

    def _open_dataset_merge_dialog(
        self, record: HistoryRecord, addition_yaml: str = "", auto_merge: bool = False,
    ) -> None:
        if not record.data_yaml or not Path(record.data_yaml).is_file():
            QMessageBox.warning(self, "基础数据集不存在", f"data.yaml 已移动或删除：\n{record.data_yaml}")
            return
        service = DatasetMergeService(self.storage_layout, self.history_registry)
        dialog = DatasetMergeDialog(service, record, self)
        self.dataset_merge_dialog = dialog
        dialog.appendImagesRequested.connect(self._start_annotation_dataset_expansion)
        dialog.merged.connect(self._incremental_dataset_ready)
        dialog.finished.connect(lambda _result: setattr(self, "dataset_merge_dialog", None))
        dialog.show()
        if addition_yaml:
            dialog.begin_with_addition(addition_yaml, auto_merge)

    def _start_annotation_dataset_expansion(self, record: HistoryRecord) -> None:
        try:
            self.annotation_page.start_dataset_expansion(record)
            if self.dataset_merge_dialog:
                self.dataset_merge_dialog.accept()
            self._switch_workspace_page(PageId.ANNOTATION)
            self._show_toast("已创建扩充项目，请添加新图片文件夹并完成审核")
        except Exception as exc:
            QMessageBox.warning(self, "无法继续原标注项目", str(exc))

    def _annotation_incremental_merge_requested(
        self, base_yaml: str, addition_yaml: str, base_record_id: str,
    ) -> None:
        record = next(
            (item for item in self.history_registry.scan() if item.record_id == base_record_id), None
        )
        if record is None:
            base_path = Path(base_yaml).resolve()
            record = HistoryRecord(
                "dataset", f"{base_path.parent.name} · 基础数据集", str(base_path.parent),
                data_yaml=str(base_path), primary_artifact=str(base_path),
            )
        self._open_dataset_merge_dialog(record, addition_yaml, auto_merge=True)

    def _training_records_for_dataset(self, data_yaml: Path) -> list[HistoryRecord]:
        target = data_yaml.resolve()
        records = []
        for record in self.history_registry.scan():
            if record.task_type != "training" or not record.best_pt or not Path(record.best_pt).is_file():
                continue
            try:
                if record.data_yaml and Path(record.data_yaml).resolve() == target:
                    records.append(record)
            except OSError:
                continue
        return records

    def _incremental_dataset_ready(self, result, base_record: HistoryRecord) -> None:
        self._annotation_dataset_ready(str(result.data_yaml))
        if hasattr(self, "history_page"):
            self.history_page.refresh()
        candidates = self._training_records_for_dataset(Path(base_record.data_yaml))
        latest = candidates[0] if candidates else None
        box = QMessageBox(self)
        box.setWindowTitle("增量数据集已生成")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(
            f"增量数据集已生成：{result.output_dir.name}\n"
            f"train/val：{result.plan.final_train_images}/{result.plan.final_val_images}\n\n"
            "请选择训练起点。旧 best.pt 仅作为新数据微调的初始化权重，不恢复优化器或累计 epoch。"
        )
        fine_tune = box.addButton("使用旧 best.pt 微调", QMessageBox.ButtonRole.AcceptRole)
        official = box.addButton("使用官方预训练模型", QMessageBox.ButtonRole.ActionRole)
        later = box.addButton("暂不训练", QMessageBox.ButtonRole.RejectRole)
        fine_tune.setEnabled(latest is not None)
        box.setDefaultButton(fine_tune if latest else official)
        box.exec()
        clicked = box.clickedButton()
        if clicked is later:
            self._show_toast("增量数据集已保存，可稍后从历史记录进入训练")
            return
        self.pending_continuation = None
        self.continuation_label.setVisible(False)
        self.train_data_edit.setText(str(result.data_yaml))
        yolo_type = latest.yolo_type if latest and latest.yolo_type else self.train_yolo_combo.currentText()
        if yolo_type:
            index = self.train_yolo_combo.findText(yolo_type)
            if index >= 0:
                self.train_yolo_combo.setCurrentIndex(index)
        if clicked is fine_tune and latest is not None:
            self.train_model_edit.setText(str(Path(latest.best_pt).resolve()))
            self.continuation_label.setText(
                f"新数据微调：使用 {Path(latest.best_pt).parent.parent.name} 的 best.pt 初始化；"
                "本次 epoch 独立计算，不恢复旧优化器，不计入旧累计轮数。"
            )
            self.continuation_label.setVisible(True)
        else:
            cached = self.pretrained_manager.cached_path(yolo_type)
            self.train_model_edit.setText(str(cached) if cached.is_file() else "")
            self._refresh_pretrained_status()
        recommendation = initial_epoch_recommendation(count_training_images(Path(result.data_yaml)))
        self.train_epochs_spin.setValue(recommendation.recommended)
        self.train_patience_spin.setValue(recommendation.patience)
        self._refresh_epoch_advice()
        self._switch_workspace_page(PageId.TRAINING)
        self.training_workspace_tabs.setCurrentIndex(0)
        self._show_toast("已回填增量 data.yaml 和训练起点，请确认参数后开始训练")

    def _set_available_training_result(
        self,
        best_pt: str | Path | None,
        yolo_type: str = "",
        run_dir: str | Path | None = None,
    ) -> None:
        path = Path(best_pt).resolve() if best_pt else None
        available = bool(path and path.is_file() and path.suffix.lower() == ".pt")
        self.last_training_best = path if available else None
        self.last_training_run = Path(run_dir).resolve() if available and run_dir else (path.parent.parent if available and path else None)
        self.last_training_yolo_type = yolo_type if available else ""
        self.use_best_btn.setEnabled(available)
        self.training_result_banner.setVisible(available)
        if not available or not path:
            self.training_result_path_label.clear()
            self.training_result_path_label.setToolTip("")
            self._refresh_training_next_action()
            return
        run_name = self.last_training_run.name if self.last_training_run else path.parent.parent.name
        type_text = f" · {yolo_type}" if yolo_type else ""
        self.training_result_path_label.setText(f"运行 {run_name}{type_text}\n{path}")
        self.training_result_path_label.setToolTip(str(path))
        self._refresh_training_next_action()

    def _analysis_best_model_available(self, best_pt: str, yolo_type: str, run_dir: Path) -> None:
        self._set_available_training_result(best_pt or None, yolo_type, run_dir)

    def _history_use_training(self, record: HistoryRecord) -> None:
        if record.data_yaml: self.train_data_edit.setText(record.data_yaml)
        model = record.best_pt if record.best_pt and Path(record.best_pt).is_file() else record.train_model
        if model: self.train_model_edit.setText(model)
        if record.yolo_type:
            index = self.train_yolo_combo.findText(record.yolo_type)
            if index >= 0: self.train_yolo_combo.setCurrentIndex(index)
        params = record.parameters
        for key, widget in (("imgsz", self.train_imgsz_spin), ("epochs", self.train_epochs_spin), ("batch", self.train_batch_spin), ("workers", self.train_workers_spin)):
            if key in params:
                try: widget.setValue(int(params[key]))
                except (TypeError, ValueError): pass
        if params.get("train_device") is not None: self.train_device_edit.setText(str(params["train_device"]))
        self._set_available_training_result(record.best_pt or None, record.yolo_type, record.output_dir)
        self._switch_workspace_page(PageId.TRAINING)
        self._set_stage("历史训练已完成")
        if self.last_training_best:
            self._show_toast("已恢复训练记录，可使用 best.pt 转换或继续训练")
        else:
            self._show_toast("已恢复训练记录，但 best.pt 不存在")

    def _history_continue_training(self, record: HistoryRecord) -> None:
        self._prepare_continuation(Path(record.output_dir), record.record_id)

    def _analysis_continue_training(self, run_dir) -> None:
        if run_dir: self._prepare_continuation(Path(run_dir))

    def _prepare_continuation(self, parent_run: Path, parent_record_id: str = "") -> None:
        try:
            snapshot = snapshot_training_run(parent_run)
            progress = inspect_training_run_epochs(parent_run)
            completed = progress.completed_epochs
            best_epoch = progress.best_epoch
            recommendation = snapshot.recommendation
            default_target = recommendation.recommended if recommendation else max(completed + 10, 20)
            target, ok = QInputDialog.getInt(
                self, "继续训练到目标总轮数",
                f"上次实际完成 {completed} 轮，best.pt 来自第 {best_epoch or '-'} 轮。\n请输入目标总轮数：",
                max(default_target, int(best_epoch or 0) + 1), 1, 100000,
            )
            if not ok: return
            if recommendation and target > recommendation.maximum:
                answer = QMessageBox.question(
                    self, "超过建议上限",
                    f"当前建议范围为 {recommendation.minimum}–{recommendation.maximum} 轮。仍要以 {target} 为目标吗？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes: return
            continuation, params = build_training_continuation(parent_run, target, parent_record_id)
            self.pending_continuation = continuation
            self.train_data_edit.setText(str(params.get("data_yaml", "")))
            self.train_model_edit.setText(str(continuation.source_checkpoint))
            if params.get("yolo_type"):
                index = self.train_yolo_combo.findText(str(params["yolo_type"]))
                if index >= 0: self.train_yolo_combo.setCurrentIndex(index)
            for key, widget in (("imgsz", self.train_imgsz_spin), ("batch", self.train_batch_spin), ("workers", self.train_workers_spin)):
                if key in params: widget.setValue(int(params[key]))
            if params.get("train_device") is not None: self.train_device_edit.setText(str(params["train_device"]))
            self.train_epochs_spin.setValue(continuation.additional_epochs)
            if recommendation: self.train_patience_spin.setValue(min(recommendation.patience, max(3, continuation.additional_epochs // 2)))
            self.continuation_label.setText(
                f"从 {parent_run.name} 的 best.pt（epoch {continuation.source_epoch}）继续；"
                f"本次新增 {continuation.additional_epochs} 轮，目标等效 {target} 轮。将创建新编号，不覆盖父运行。"
            )
            self.continuation_label.setVisible(True)
            self.training_workspace_tabs.setCurrentIndex(0); self._switch_workspace_page(PageId.TRAINING)
        except Exception as exc:
            QMessageBox.warning(self, "无法继续训练", str(exc))

    def _refresh_epoch_advice(self, *_args) -> None:
        if not hasattr(self, "epoch_advice_label"): return
        path = Path(self.train_data_edit.text().strip())
        if not path.is_file(): self.epoch_advice_label.setText("选择有效 data.yaml 后显示建议轮数"); return
        recommendation = initial_epoch_recommendation(count_training_images(path))
        self.epoch_advice_label.setText(
            f"建议 {recommendation.minimum}–{recommendation.maximum} 轮，推荐 {recommendation.recommended}；"
            f"patience={recommendation.patience}。{recommendation.rationale}。建议仅供参考。"
        )

    def _history_use_conversion(self, record: HistoryRecord) -> None:
        model = record.train_model or str(record.parameters.get("input_model", ""))
        if model: self.model_path_edit.setText(model)
        if record.device:
            index = self.device_combo.findText(record.device)
            if index >= 0: self.device_combo.setCurrentIndex(index)
        if record.yolo_type:
            index = self.yolo_combo.findText(record.yolo_type)
            if index >= 0: self.yolo_combo.setCurrentIndex(index)
        self._switch_workspace_page(PageId.CONVERT)
        self._show_toast("已恢复转换参数，请检查校准集后再次转换")

    def _history_use_best(self, path: str, yolo_type: str) -> None:
        self._set_available_training_result(path, yolo_type)
        self._use_best_for_conversion()

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "Models (*.onnx *.pt)")
        if path:
            self.model_path_edit.setText(path); self._on_model_selected(path)

    def _browse_calib_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择校准图片目录")
        if path: self.calib_dir_edit.setText(path)

    def _browse_test_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择测试图片", "", "Images (*.jpg *.jpeg *.png *.bmp);;All files (*.*)")
        if path: self.test_image_edit.setText(path)

    def _browse_labels(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 labels 文件", "", "Text (*.txt *.names);;All files (*.*)")
        if path: self.labels_edit.setPlainText(Path(path).read_text(encoding="utf-8"))

    def _browse_train_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 data.yaml", "", "YAML (*.yaml *.yml);;All files (*.*)")
        if path:
            self.train_data_edit.setText(path)
            self._show_toast("已选择训练数据集")

    def _browse_train_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择训练模型或配置", "", "Models (*.pt *.yaml *.yml);;All files (*.*)")
        if path:
            self.train_model_edit.setText(path)
            self._infer_train_yolo_from_path(Path(path))
            self._show_toast("已选择训练模型")

    def _refresh_pretrained_status(self, *_args) -> None:
        if not hasattr(self, "pretrained_status_label"): return
        yolo_type = self.train_yolo_combo.currentText()
        path = self.pretrained_manager.cached_path(yolo_type)
        if self.pretrained_manager.is_ready(yolo_type):
            self.pretrained_status_label.setText(f"已就绪：{path.name}")
            self.pretrained_status_label.setToolTip(str(path))
            if not self.train_model_edit.text().strip(): self.train_model_edit.setText(str(path))
            self.prepare_model_btn.setText("重新校验官方模型")
        else:
            self.pretrained_status_label.setText(f"未准备：{path.name}")
            self.pretrained_status_label.setToolTip(str(path))
            self.prepare_model_btn.setText("下载并准备官方模型")

    def _toggle_yolo_download_advanced(self, checked: bool) -> None:
        if hasattr(self, "yolo_mirror_label"): self.yolo_mirror_label.setVisible(checked)
        if hasattr(self, "yolo_mirror_edit"): self.yolo_mirror_edit.setVisible(checked)
        if hasattr(self, "yolo_advanced_toggle"):
            self.yolo_advanced_toggle.setText("隐藏高级下载设置" if checked else "显示高级下载设置")

    def _prepare_official_model(self) -> None:
        if self.model_thread and self.model_thread.isRunning():
            QMessageBox.information(self, "模型任务运行中", "请等待当前下载完成或先取消。")
            return
        self._save_settings_from_ui_no_popup()
        yolo_type = self.train_yolo_combo.currentText()
        self.model_thread = QThread(self)
        self.model_worker = ModelPrepareWorker(self.pretrained_manager, yolo_type)
        self.model_worker.moveToThread(self.model_thread)
        self.model_thread.started.connect(self.model_worker.run)
        self.model_worker.progress.connect(self._model_prepare_progress)
        self.model_worker.finished.connect(self._model_prepare_ready)
        self.model_worker.failed.connect(self._model_prepare_failed)
        self.model_worker.finished.connect(self.model_thread.quit)
        self.model_worker.failed.connect(self.model_thread.quit)
        self.model_thread.finished.connect(self.model_worker.deleteLater)
        self.model_thread.finished.connect(self._model_prepare_finished)
        self.prepare_model_btn.setEnabled(False); self.import_model_btn.setEnabled(False); self.cancel_model_btn.setEnabled(True)
        self.pretrained_status_label.setText("正在连接模型下载源…")
        self.model_thread.start()

    def _model_prepare_progress(self, current: int, total: int, message: str) -> None:
        if total > 0: self.pretrained_status_label.setText(f"{message}：{current * 100 // total}%")
        else: self.pretrained_status_label.setText(f"{message}：{current // (1024 * 1024)} MB")

    def _model_prepare_ready(self, path: Path) -> None:
        self.train_model_edit.setText(str(path)); self.pretrained_status_label.setText(f"已就绪：{path.name}")
        self._show_toast(f"官方预训练模型已准备：{path.name}")

    def _model_prepare_failed(self, message: str) -> None:
        self.pretrained_status_label.setText("模型准备失败")
        QMessageBox.warning(self, "模型准备失败", message)

    def _model_prepare_finished(self) -> None:
        self.prepare_model_btn.setEnabled(True); self.import_model_btn.setEnabled(True); self.cancel_model_btn.setEnabled(False)
        if self.model_thread: self.model_thread.deleteLater()
        self.model_thread = None; self.model_worker = None
        self._refresh_pretrained_status()

    def _import_pretrained_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入可信的 YOLO .pt 权重", "", "PyTorch (*.pt)")
        if not path: return
        try:
            target = self.pretrained_manager.import_local(Path(path), self.train_yolo_combo.currentText())
            self.train_model_edit.setText(str(target)); self._refresh_pretrained_status()
            self._show_toast(f"离线模型已导入：{target.name}")
        except Exception as exc:
            QMessageBox.warning(self, "离线模型不可用", str(exc))

    def _use_current_model_for_training(self) -> None:
        text = self.model_path_edit.text().strip()
        if text:
            self.train_model_edit.setText(text)
            self._infer_train_yolo_from_path(Path(text))
            self._show_toast("已使用当前模型作为训练初始模型")

    def _infer_train_yolo_from_path(self, path: Path) -> None:
        name = path.name.lower()
        inferred = None
        if "yolo26" in name:
            inferred = "yolo26"
        elif "yolo11" in name:
            inferred = "yolo11"
        elif "yolov8" in name or "yolo8" in name:
            inferred = "yolov8"
        elif "yolov5" in name or "yolo5" in name:
            inferred = "yolov5"
        if inferred:
            idx = self.train_yolo_combo.findText(inferred)
            if idx >= 0:
                self.train_yolo_combo.setCurrentIndex(idx)
                self.yolo_combo.setCurrentIndex(self.yolo_combo.findText(inferred))
                self._refresh_status_card()

    def _build_training_request(self, run_command: bool = True) -> TrainingRequest:
        self._save_settings_from_ui_no_popup()
        data_yaml = Path(self.train_data_edit.text().strip())
        train_model_text = self.train_model_edit.text().strip()
        if not train_model_text:
            raise ValueError("训练模型/配置不能为空")
        project = Path(self.train_project_edit.text().strip() or Path(self.settings.output_dir) / "runs" / "detect")
        name = self.train_name_edit.text().strip() or "train"
        return TrainingRequest(
            data_yaml=data_yaml,
            train_model=Path(train_model_text) if Path(train_model_text).suffix.lower() in {".pt", ".yaml", ".yml"} else train_model_text,
            yolo_type=self.train_yolo_combo.currentText(),
            imgsz=self.train_imgsz_spin.value(),
            epochs=self.train_epochs_spin.value(),
            batch=self.train_batch_spin.value(),
            train_device=self.train_device_edit.text().strip() or "0",
            workers=self.train_workers_spin.value(),
            patience=self.train_patience_spin.value(),
            train_project=project,
            train_name=name,
            run_command=run_command,
            continuation=self.pending_continuation,
        )

    def _on_model_selected(self, path: str) -> None:
        self.statusBar().showMessage(f"当前模型：{path}")
        self._refresh_status_card()
        self._flash_widget(self.model_path_edit)
        self._parse_current_model()

    def _parse_current_model(self) -> None:
        path = Path(self.model_path_edit.text().strip())
        if not path.exists():
            QMessageBox.warning(self, "无法解析", "请选择存在的 .onnx 或 .pt 文件。")
            return
        if path.suffix.lower() not in {".onnx", ".pt"}:
            QMessageBox.warning(self, "无法解析", "仅支持 .onnx / .pt")
            return
        self._flash_widget(self.model_path_edit)
        kind = "ONNX" if path.suffix.lower() == ".onnx" else "PT"
        self._set_stage(f"解析 {kind}")
        self._set_progress_busy(f"正在解析 {kind}...")
        self._show_toast(f"正在解析模型：{path.name}")
        self.log_text.appendPlainText(f"\n[解析开始] {path}\n")
        self._switch_workspace_page(0)
        self._set_parse_busy(True)
        pt_service = None
        if path.suffix.lower() == ".pt":
            conversion_python = self.settings.conversion_python_executable
            if not conversion_python:
                self._set_parse_busy(False)
                self._parse_failed("尚未配置 PT/ONNX 转换 Python。请打开环境准备并修复项目转换环境。")
                return
            pt_service = PtInspectionService(conversion_python, self.project_root)
        self.parse_thread = QThread(self)
        self.parse_worker = ParseWorker(path, pt_service)
        self.parse_worker.moveToThread(self.parse_thread)
        self.parse_thread.started.connect(self.parse_worker.run)
        self.parse_worker.finished.connect(self._parse_finished)
        self.parse_worker.failed.connect(self._parse_failed)
        self.parse_worker.finished.connect(self.parse_thread.quit)
        self.parse_worker.failed.connect(self.parse_thread.quit)
        self.parse_thread.finished.connect(self.parse_thread.deleteLater)
        self.parse_thread.start()

    def _parse_finished(self, kind: str, info: object) -> None:
        self._set_parse_busy(False)
        if kind == "onnx":
            self._apply_onnx_info(info)
        else:
            self._apply_pt_info(info)
        self._finish_progress("解析完成")

    def _parse_failed(self, message: str) -> None:
        self._set_parse_busy(False)
        self._hide_progress_later()
        self._set_stage("解析失败")
        self._append_log(f"\n[解析失败] {message}\n")
        self._show_toast("解析失败，详情见任务日志")
        self._switch_workspace_page(5)
        repairable = "修复项目转换环境" in message or "缺少" in message
        self.dialog_presenter.present(
            "pt-parse-failed:" + ("repair" if repairable else "load"),
            "PT 解析环境不完整" if repairable else "模型解析失败",
            message,
            level="critical" if not repairable else "warning",
            action_text="打开环境准备" if repairable else "",
            on_action=self._open_environment_setup if repairable else None,
            is_stale=lambda: not self.isVisible(),
        )

    def _apply_onnx_info(self, info: OnnxInfo) -> None:
        self.current_onnx_info = info; self.current_pt_info = None
        self.current_recommendation = None
        self.nodes_page.clear_recommendation()
        width, height = infer_input_hw(info, self.width_spin.value(), self.height_spin.value())
        self.width_spin.setValue(width); self.height_spin.setValue(height)
        if info.primary_input: self.input_name_edit.setText(info.primary_input.name)
        inferred = infer_yolo_type_from_onnx(info)
        if inferred:
            idx = self.yolo_combo.findText(inferred)
            if idx >= 0:
                self.yolo_combo.setCurrentIndex(idx)
                self._flash_widget(self.yolo_combo)
                self._show_toast(f"已根据 ONNX 自动切换 YOLO 类型：{inferred}")
        self.output_names_edit.setText(",".join(info.candidate_output_names))
        self.output_names_source = "graph"
        result = recommend_outputs(info, self.yolo_combo.currentText(), self.device_combo.currentText())
        self.current_recommendation = result
        self.nodes_page.set_recommendation(result, self.device_combo.currentText(), self.yolo_combo.currentText())
        if result.output_names:
            self.output_names_edit.setText(result.output_text)
            self.output_names_source = "recommended"
            self.statusBar().showMessage(f"已自动应用官方{result.scheme}：{len(result.output_names)}/{result.expected_count} 节点")
        elif self.device_combo.currentText() == "MaixCAM2":
            self.output_names_edit.clear()
            self.output_names_source = "auto"
            self.statusBar().showMessage(
                f"MaixCAM2 官方输出节点不完整，已阻止回退到 graph outputs：{result.warning or result.reason}"
            )
        self._flash_widget(self.output_names_edit)
        self._set_onnx_overview(info)
        self._refresh_node_table()
        self._switch_workspace_page(0)
        self._set_stage("完成")
        self.statusBar().showMessage(f"ONNX 解析完成：{len(info.nodes)} nodes")

    def _apply_pt_info(self, info: PtInfo) -> None:
        self.current_pt_info = info; self.current_onnx_info = None; self.visible_nodes = []
        self.current_recommendation = None
        self.output_names_edit.clear()
        self.output_names_source = "auto"
        self.nodes_page.clear_recommendation()
        self.node_table.setRowCount(0); self.node_detail_text.clear()
        if info.names:
            self.labels_edit.setPlainText(info.labels_text)
            self._flash_widget(self.labels_edit)
        if info.yolo_type:
            idx = self.yolo_combo.findText(info.yolo_type)
            if idx >= 0:
                self.yolo_combo.setCurrentIndex(idx)
                self._flash_widget(self.yolo_combo)
                self._show_toast(f"已根据 PT 自动切换 YOLO 类型：{info.yolo_type}")
        self._set_pt_overview(info)
        self._switch_workspace_page(0)
        self._set_stage("完成")
        self.statusBar().showMessage(f"PT 解析完成：labels={len(info.names)} task={info.task or 'unknown'}")

    def _set_onnx_overview(self, info: OnnxInfo) -> None:
        inferred_type, inferred_reason = infer_yolo_type_from_onnx_with_reason(info)
        inferred = inferred_type or "未能可靠推断"
        reason = inferred_reason or "建议结合 PT 元信息或导出时保留更明确的节点名"
        lines = [f"文件: {info.path}", f"YOLO 类型推断: {inferred}", f"推断依据: {reason}", f"Producer: {info.producer_name or '-'}", f"Opset: {', '.join(info.opset_imports) or '-'}", f"节点数: {len(info.nodes)}", "", "Inputs:"]
        for i in info.inputs: lines.append(f"  - {i.name} shape={i.shape_text} dtype={i.dtype}")
        lines.append("\nOutputs / Candidates:")
        for o in info.outputs: lines.append(f"  - {o.name} shape={o.shape_text} dtype={o.dtype}")
        if not info.outputs:
            for name in info.candidate_output_names: lines.append(f"  - {name}")
        lines.append("\nOp 统计:")
        for op, count in list(info.op_counts.items())[:40]: lines.append(f"  - {op}: {count}")
        self.overview_text.setPlainText("\n".join(lines))

    def _set_pt_overview(self, info: PtInfo) -> None:
        lines = [
            f"文件: {info.path}",
            f"推断 YOLO 类型: {info.yolo_type or '未能可靠推断'}",
            f"推断依据: {info.inference_reason or '建议先导出 ONNX 后根据节点结构继续判断'}",
            f"task: {info.task or '-'}",
            f"nc: {info.nc if info.nc is not None else '-'}",
            f"stride: {info.stride or '-'}",
            f"labels: {len(info.names)}",
            "",
            "Checkpoint keys:",
        ]
        lines.extend(f"  - {k}" for k in info.raw_keys[:80])
        lines.append("\n元信息:")
        for k, v in info.summary.items():
            lines.append(f"  - {k}: {v}")
        if info.names:
            lines.append("\nLabels:")
            lines.append(info.labels_text)
        lines.append("\n提示：PT 图结构需要先导出 ONNX 后再查看节点表。")
        self.overview_text.setPlainText("\n".join(lines))

    def _refresh_node_table(self) -> None:
        nodes = self.current_onnx_info.nodes if self.current_onnx_info else []
        self.visible_nodes = filter_nodes(nodes, self.node_search_edit.text())
        self.node_table.setRowCount(len(self.visible_nodes))
        recommendation_by_node: dict[int, tuple[int, str]] = {}
        if self.current_recommendation:
            roles = self.current_recommendation.roles or []
            for order, node_index in enumerate(self.current_recommendation.matched_nodes, start=1):
                role = roles[order - 1] if order <= len(roles) else f"推荐节点 {order}"
                recommendation_by_node[node_index] = (order, role)
        tokens = theme_tokens(self.settings.theme_mode)
        for row, node in enumerate(self.visible_nodes):
            recommendation = recommendation_by_node.get(node.index)
            status = f"推荐 {recommendation[0]}" if recommendation else ""
            values = [status, str(node.index), node.display_name, node.op_type, ", ".join(node.inputs), ", ".join(node.outputs)]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, node.index)
                item.setData(Qt.ItemDataRole.UserRole + 1, recommendation[0] if recommendation else 0)
                if recommendation:
                    item.setBackground(QColor(tokens["recommended_soft"]))
                    item.setForeground(QColor(tokens["recommended"]))
                    item.setToolTip(f"官方推荐 {recommendation[0]}：{recommendation[1]}")
                self.node_table.setItem(row, col, item)
        self.statusBar().showMessage(f"节点显示：{len(self.visible_nodes)} / {len(nodes)}")

    def _selected_node(self) -> NodeInfo | None:
        row = self.node_table.currentRow()
        if row < 0 or row >= len(self.visible_nodes): return None
        return self.visible_nodes[row]

    def _locate_recommended_node(self, node_index: int) -> None:
        if self.node_search_edit.text():
            self.node_search_edit.clear()
        for row, node in enumerate(self.visible_nodes):
            if node.index == node_index:
                self.node_table.setCurrentCell(row, 2)
                item = self.node_table.item(row, 2)
                if item:
                    self.node_table.scrollToItem(item, QTableWidget.ScrollHint.PositionAtCenter)
                self._show_selected_node_detail()
                self._flash_widget(self.node_table)
                self.statusBar().showMessage(f"已定位推荐节点 #{node_index}")
                return

    def _show_selected_node_detail(self) -> None:
        node = self._selected_node()
        if not node:
            self.node_detail_text.clear(); return
        lines = [f"#{node.index} {node.display_name}", f"op_type: {node.op_type}", f"domain: {node.domain or '-'}", "", "Inputs:"]
        lines.extend(f"  - {x}" for x in node.inputs)
        lines.append("\nOutputs:"); lines.extend(f"  - {x}" for x in node.outputs)
        lines.append("\nAttributes:")
        if node.attributes:
            lines.extend(f"  - {k}: {v}" for k, v in node.attributes.items())
        else:
            lines.append("  - none")
        self.node_detail_text.setPlainText("\n".join(lines))


    def _recommend_output_names(self) -> None:
        if not self.current_onnx_info:
            QMessageBox.information(self, "推荐输出节点", "请先解析 ONNX；PT 需先导出 ONNX 后才能推荐图节点。")
            return
        compatibility = validate_onnx_conversion(
            self.current_onnx_info,
            self.yolo_combo.currentText(),
            self.device_combo.currentText(),
            self.output_names_edit.text().strip(),
            self.output_names_source,
        )
        if compatibility.errors:
            message = "\n".join(f"• {item}" for item in compatibility.errors)
            self.statusBar().showMessage("模型兼容性检查未通过，未回填输出节点")
            QMessageBox.warning(self, "模型兼容性检查未通过", message)
            return
        result = recommend_outputs(self.current_onnx_info, self.yolo_combo.currentText(), self.device_combo.currentText())
        self.current_recommendation = result
        self.nodes_page.set_recommendation(result, self.device_combo.currentText(), self.yolo_combo.currentText())
        if result.output_text:
            self.output_names_edit.setText(result.output_text)
            self.output_names_source = "recommended"
            self._flash_widget(self.output_names_edit)
        self._refresh_node_table()
        if result.matched_nodes:
            self._switch_workspace_page(1)
        message = result.reason if not result.warning else f"{result.reason}；{result.warning}"
        self.statusBar().showMessage(f"推荐输出节点：{message}")
        self._show_toast(f"推荐完成：{message}" if result.output_text else f"未自动回填：{message}")
        self._set_stage("推荐输出节点")
    def _selected_outputs_text(self) -> str:
        node = self._selected_node()
        return ",".join(node.outputs) if node else ""

    def _copy_selected_outputs(self) -> None:
        text = self._selected_outputs_text()
        if text:
            QApplication.clipboard().setText(text)
            self.statusBar().showMessage(f"已复制 outputs: {text}")
            self._show_toast("已复制节点 outputs")

    def _fill_selected_outputs(self, replace: bool) -> None:
        text = self._selected_outputs_text()
        if not text: return
        if replace or not self.output_names_edit.text().strip():
            self.output_names_edit.setText(text)
            self._flash_widget(self.output_names_edit)
        else:
            old = self.output_names_edit.text().strip().rstrip(",")
            self.output_names_edit.setText(old + "," + text)
            self._flash_widget(self.output_names_edit)
        self.output_names_source = "manual"

    def _mark_output_names_manual(self, _text: str) -> None:
        self.output_names_source = "manual"

    def _open_netron(self) -> None:
        path = Path(self.model_path_edit.text().strip())
        if not path.exists():
            QMessageBox.warning(self, "Netron", "请先选择存在的模型文件。")
            return
        try:
            self._save_settings_from_ui_no_popup()
            if self.netron_process is not None and self.netron_process.poll() is None and self.netron_model == path:
                webbrowser.open(self.netron_url)
                self._append_log(f"\n[Netron] 复用已运行的服务：{self.netron_url}\n")
                self._show_toast(f"Netron 已打开：{self.netron_url}")
                self._switch_workspace_page(5)
                return
            plan = build_netron_launch_plan(path, self.settings.python_executable, shutil.which("netron"))
            self._append_log(f"\n[Netron] 启动方式：{plan.mode}\n[Netron] 命令：{' '.join(plan.command)}\n[Netron] 地址：{plan.url}\n")
            self.netron_process = launch_netron(plan, Path.cwd(), open_browser=True)
            self.netron_url = plan.url
            self.netron_model = path
            self._show_toast(f"Netron 已启动：{plan.url}")
            self._switch_workspace_page(5)
        except Exception as exc:
            msg = str(exc)
            self._append_log(f"\n[Netron 启动失败] {msg}\n")
            self._show_toast("Netron 启动失败，详情见日志")
            QMessageBox.information(self, "Netron 启动失败", msg)

    def _build_request(self, run_commands: bool = True) -> ConversionRequest:
        self._save_settings_from_ui_no_popup()
        model = Path(self.model_path_edit.text().strip())
        if not model.exists(): raise ValueError("模型文件不存在")
        labels = self.labels_edit.toPlainText().strip()
        if not parse_labels(labels): raise ValueError("labels 不能为空")
        calib = Path(self.calib_dir_edit.text().strip()) if self.calib_dir_edit.text().strip() else None
        test_img = Path(self.test_image_edit.text().strip()) if self.test_image_edit.text().strip() else None
        return ConversionRequest(
            input_model=model, device=self.device_combo.currentText(), yolo_type=self.yolo_combo.currentText(),
            input_width=self.width_spin.value(), input_height=self.height_spin.value(), labels_text=labels,
            calib_dir=calib, calib_count=self.calib_count_spin.value(), output_names=self.output_names_edit.text().strip(),
            input_name=self.input_name_edit.text().strip(), test_image=test_img, run_commands=run_commands,
            output_names_source=self.output_names_source,
        )

    def _preview_commands(self) -> None:
        try:
            req = self._build_request(run_commands=False)
            out = create_output_dir(Path(self.settings.output_dir) / "_preview", req.input_model, req.device)
            try:
                onnx_path = req.input_model if req.input_model.suffix.lower() == ".onnx" else out / f"{req.input_model.stem}.onnx"
                variables = build_variables(req, self.settings, out, onnx_path, self.current_onnx_info, out / f"{req.input_model.stem}.mud")
                names = model_names(req)
                lines = [
                    "转换预览:",
                    f"  当前后端: {variables.get('device_backend')}",
                    f"  Docker 工作目录: {variables.get('docker_workdir')}",
                    f"  预计输出: {names['cvimodel'] if req.device == 'MaixCAM' else names['npu_axmodel'] + ' / ' + names['vnpu_axmodel']}",
                    "",
                    "变量:",
                ] + [f"  {k} = {v}" for k, v in variables.items()]
                if req.input_model.suffix.lower() == ".pt":
                    export_template = self.settings.templates.pt_export_yolov5 if req.yolo_type == "yolov5" else self.settings.templates.pt_export_ultralytics
                    lines += ["", "PT -> ONNX:", render_template(export_template, variables)]
                if req.device == "MaixCAM2":
                    convert_template = self.settings.templates.maixcam2_docker if variables.get("device_backend") == "docker" else self.settings.templates.maixcam2
                else:
                    convert_template = self.settings.templates.maixcam_docker if variables.get("device_backend") == "docker" else self.settings.templates.maixcam
                if variables.get("device_backend") == "docker":
                    docker_inputs, docker_outputs = preview_docker_sync_commands(req, self.settings, out, onnx_path, variables)
                    lines += ["", "Docker 同步输入文件:"] + docker_inputs
                    lines += ["", f"{req.device} Docker 内部转换:", render_template(convert_template, variables)]
                    lines += ["", "Docker 复制输出回本地:"] + docker_outputs
                else:
                    lines += ["", f"{req.device} 转换:", render_template(convert_template, variables)]
                lines.append("\n提示：预览不会执行命令，实际输出目录会在转换时重新创建。")
                self.command_preview_text.setPlainText("\n".join(lines))
                self._switch_workspace_page(4)
            finally:
                try: out.rmdir()
                except Exception: pass
        except Exception as exc:
            QMessageBox.warning(self, "预览失败", str(exc))

    def _preflight_check(self, request: ConversionRequest) -> list[str]:
        issues: list[str] = []
        if not parse_labels(request.labels_text): issues.append("labels 为空")
        if request.test_image and not request.test_image.exists(): issues.append(f"测试图片不存在：{request.test_image}")
        if not request.output_names and request.input_model.suffix.lower() == ".onnx": issues.append("output_names 为空，建议先解析/推荐输出节点")
        if request.device == "MaixCAM2": issues.append("提示：MaixCAM2 将生成 NPU/VNPU 双 axmodel")
        try:
            request_path = request.input_model.resolve()
        except OSError:
            request_path = request.input_model.absolute()
        if self.current_pt_info:
            try:
                current_path = self.current_pt_info.path.resolve()
            except OSError:
                current_path = self.current_pt_info.path.absolute()
            if current_path == request_path:
                issues.extend(model_type_selection_errors(
                    request.yolo_type,
                    self.current_pt_info.yolo_type,
                    self.current_pt_info.inference_reason,
                ))
        if self.current_onnx_info:
            try:
                current_path = self.current_onnx_info.path.resolve()
            except OSError:
                current_path = self.current_onnx_info.path.absolute()
            if current_path == request_path:
                compatibility = validate_onnx_conversion(
                    self.current_onnx_info,
                    request.yolo_type,
                    request.device,
                    request.output_names,
                    request.output_names_source,
                )
                issues.extend(compatibility.errors)
                issues.extend(f"提示：{notice}" for notice in compatibility.notices)
        try:
            result = preflight_conversion(request, self.settings, auto_start=True)
            request.resolved_backend = result.backend
            issues.extend(result.errors)
            issues.extend(f"风险：{warning}" for warning in result.warnings)
            issues.extend(f"提示：{notice}" for notice in result.notices)
            variables = build_variables(request, self.settings, Path(self.settings.output_dir) / "_preflight", request.input_model, self.current_onnx_info, Path("preview.mud"))
            if variables.get("device_backend") == "docker":
                assert_safe_docker_workdir(str(variables["docker_workdir"]))
                issues.append(f"提示：Docker 安全工作目录：{variables['docker_workdir']}")
        except Exception as exc:
            issues.append(f"Docker 工作目录安全检查失败：{exc}")
        return issues

    def _run_preflight_check_ui(self) -> None:
        try:
            req = self._build_request(run_commands=False)
            issues = self._preflight_check(req)
            if issues:
                self.command_preview_text.setPlainText("转换前检查：\n" + "\n".join(f"- {x}" for x in issues))
            else:
                self.command_preview_text.setPlainText("转换前检查通过：未发现阻断问题。")
            self._switch_workspace_page(4)
            self._show_toast("转换前检查完成")
        except Exception as exc:
            self.command_preview_text.setPlainText(f"转换前检查失败：\n- {exc}")
            self._switch_workspace_page(4)
            self._show_toast("转换前检查失败")
            self.dialog_presenter.present(
                "conversion-preflight-exception", "转换前检查失败", str(exc),
                level="critical", action_text="打开环境准备", on_action=self._open_environment_setup,
                is_stale=lambda: not self.isVisible(),
            )

    def _preview_training_command(self) -> None:
        try:
            req = self._build_training_request(run_command=False)
            command = render_training_command(req, self.settings)
            variables = {
                "data_yaml": req.data_yaml,
                "train_model": req.train_model,
                "imgsz": req.imgsz,
                "epochs": req.epochs,
                "batch": req.batch,
                "train_device": req.train_device,
                "workers": req.workers,
                "train_project": req.train_project,
                "train_name": req.train_name,
            }
            lines = ["训练变量:"] + [f"  {k} = {v}" for k, v in variables.items()]
            if self.settings.output_mode == "model_workspace":
                lines += ["", self.train_workspace_preview_label.text(), "提示：实际编号在开始训练时排他分配。"]
            lines += ["", "训练命令:", command]
            self.command_preview_text.setPlainText("\n".join(lines))
            self._switch_workspace_page(4)
            self._show_toast("训练命令已生成")
        except Exception as exc:
            QMessageBox.warning(self, "训练预览失败", str(exc))

    def _format_training_environment(self, environment: dict[str, object]) -> str:
        devices = environment.get("cuda_devices") or []
        return (
            f"Python: {environment.get('executable', '-')} · "
            f"Torch: {environment.get('torch_version', environment.get('torch', '-'))} · "
            f"CUDA build: {environment.get('cuda_build') or '-'} · "
            f"CUDA 可用: {'是' if environment.get('cuda_available') else '否'} · "
            f"GPU: {', '.join(str(item) for item in devices) if devices else '-'}"
        )

    def _refresh_training_environment(self) -> dict[str, object]:
        environment = test_python_environment(self.python_executable_edit.text().strip())
        self.training_env_label.setText(self._format_training_environment(environment))
        self._show_toast("训练环境检测完成")
        return environment

    def _show_training_preflight(self, result) -> None:
        lines = ["训练环境:", self._format_training_environment(result.environment)]
        if result.errors:
            lines += ["", "阻断问题:"] + [f"- {item}" for item in result.errors]
        if result.notices:
            lines += ["", "提示:"] + [f"- {item}" for item in result.notices]
        self.command_preview_text.setPlainText("\n".join(lines))
        self.training_env_label.setText(self._format_training_environment(result.environment))
        self.training_repair_action = result.repair_action
        self.training_repair_btn.setVisible(bool(result.repair_action))
        self._switch_workspace_page(4)

    def _repair_training_environment(self) -> None:
        action = self.training_repair_action
        python = self.python_executable_edit.text().strip()
        environment = test_python_environment(python)
        if action == "install_cuda_torch" and environment.get("nvidia_driver") != "OK":
            QMessageBox.warning(self, "无法自动修复 GPU 环境", "未检测到可用 NVIDIA 驱动。应用不会自动安装驱动或 CUDA，请先安装 NVIDIA 驱动。")
            webbrowser.open("https://www.nvidia.com/Download/index.aspx")
            return
        args = training_repair_args(action)
        if not args:
            return
        answer = QMessageBox.question(
            self,
            "安装训练依赖",
            f"将在当前 Python 环境执行：\n{python} {' '.join(args)}\n\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.training_dependency_process = QProcess(self)
        self.training_dependency_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.training_dependency_process.readyReadStandardOutput.connect(
            lambda: self._append_log(bytes(self.training_dependency_process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        )
        self.training_dependency_process.finished.connect(self._training_dependencies_installed)
        self.training_repair_btn.setEnabled(False)
        self._switch_workspace_page(5)
        self._append_log(f"\n[训练依赖] {python} {' '.join(args)}\n")
        self.training_dependency_process.start(python, args)

    def _training_dependencies_installed(self, exit_code: int, _status) -> None:
        self.training_repair_btn.setEnabled(True)
        environment = self._refresh_training_environment()
        message = "训练依赖安装完成" if exit_code == 0 else f"训练依赖安装失败，退出码 {exit_code}"
        self._append_log(f"\n[训练依赖] {message}\n")
        self._show_toast(message)
        if exit_code == 0 and environment.get("cuda_available"):
            self.training_repair_btn.setVisible(False)

    def _start_training(self) -> None:
        if not self._ensure_training_model_ready():
            return
        try:
            request = self._build_training_request(run_command=True)
        except Exception as exc:
            QMessageBox.warning(self, "训练参数错误", str(exc)); return
        environment = self._refresh_training_environment()
        result = preflight_training_result(request, self.settings, environment)
        self._show_training_preflight(result)
        if result.errors:
            self._show_toast("训练前检查未通过")
            return
        run_dir, workspace_root = self.training_service.prepare_request(request)
        self._set_available_training_result(None)
        self.pending_continuation = None; self.continuation_label.setVisible(False); self.training_cancel_requested = False
        self.training_analysis_page.watch_run(run_dir, workspace_root, request.yolo_type)
        self.training_analysis_page.tabs.setCurrentIndex(0)
        self.training_workspace_tabs.setCurrentIndex(1)
        self.log_text.clear(); self._switch_workspace_page(5)
        self._set_busy(True); self.train_start_btn.setEnabled(False); self.train_cancel_btn.setEnabled(True)
        self._set_stage("训练中")
        self._set_progress_busy("训练中...")
        self.train_thread = QThread(self); self.train_worker = TrainWorker(self.training_service, request)
        self.train_worker.moveToThread(self.train_thread); self.train_thread.started.connect(self.train_worker.run)
        self.train_worker.log.connect(self._append_log); self.train_worker.finished.connect(self._training_finished); self.train_worker.failed.connect(self._training_failed)
        self.train_worker.finished.connect(self.train_thread.quit); self.train_worker.failed.connect(self.train_thread.quit)
        self.train_thread.finished.connect(self._training_thread_finished); self.train_thread.finished.connect(self.train_thread.deleteLater)
        self.train_thread.start()
        self._refresh_training_next_action()

    def _ensure_training_model_ready(self) -> bool:
        text = self.train_model_edit.text().strip()
        yolo_type = self.train_yolo_combo.currentText()
        spec = self.pretrained_manager.spec(yolo_type)
        if text and Path(text).is_file():
            return True
        if text and Path(text).suffix.lower() in {".yaml", ".yml"}:
            return True
        if not text or Path(text).name == spec.filename:
            if self.pretrained_manager.is_ready(yolo_type):
                self.train_model_edit.setText(str(self.pretrained_manager.cached_path(yolo_type)))
                return True
            self._prepare_official_model()
            self._show_toast("开始训练前正在准备官方预训练模型，完成后请再次确认训练")
            return False
        return True

    def _training_finished(self, result: TrainingResult) -> None:
        self._set_busy(False); self.train_start_btn.setEnabled(True); self.train_cancel_btn.setEnabled(False)
        self._finish_progress("训练完成")
        self._set_stage("训练完成")
        self._set_available_training_result(result.best_pt, self.train_yolo_combo.currentText(), result.output_dir)
        lines = [f"训练记录目录: {result.output_dir}", f"日志: {result.log_path}", f"best.pt: {result.best_pt or '-'}", f"last.pt: {result.last_pt or '-'}", "", "Artifacts:"]
        lines.extend(f"  - {p}" for p in result.artifacts)
        self.training_result_text.setPlainText("\n".join(lines))
        self.training_analysis_page.finish_run(result.output_dir, result.workspace_root, self.train_yolo_combo.currentText())
        self.training_workspace_tabs.setCurrentIndex(1)
        self._switch_workspace_page(2)
        self._show_toast(f"训练完成：{result.best_pt or result.output_dir}")
        self._refresh_training_next_action()
        if hasattr(self, "history_page"): self.history_page.refresh()

    def _training_failed(self, message: str) -> None:
        self._set_busy(False); self.train_start_btn.setEnabled(True); self.train_cancel_btn.setEnabled(False)
        self._hide_progress_later()
        self._set_stage("已取消" if self.training_cancel_requested else "训练失败")
        self.training_analysis_page.timer.stop()
        self.training_analysis_page.refresh()
        label = "训练已取消" if self.training_cancel_requested else "训练失败"
        self._append_log(f"\n{label}：{message}\n"); self.statusBar().showMessage(label)
        self._show_toast(label if self.training_cancel_requested else "训练失败，详情见日志")
        self._refresh_training_next_action()

    def _training_thread_finished(self) -> None:
        self.train_worker = None; self.train_thread = None
        self._refresh_training_next_action()

    def _cancel_training(self) -> None:
        self.training_cancel_requested = True
        self.training_service.cancel(); self.train_cancel_btn.setEnabled(False); self._set_stage("正在取消"); self._append_log("\n正在取消训练...\n")

    def _refresh_analysis_dependencies(self) -> None:
        status = check_analysis_dependencies(self.settings.python_executable)
        self.training_analysis_page.set_dependency_status(status)

    def _install_analysis_dependencies(self) -> None:
        if getattr(self, "analysis_install_process", None) and self.analysis_install_process.state() != QProcess.ProcessState.NotRunning:
            return
        self.analysis_install_process = QProcess(self)
        self.analysis_install_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.analysis_install_process.readyReadStandardOutput.connect(
            lambda: self._append_log(bytes(self.analysis_install_process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        )
        self.analysis_install_process.finished.connect(self._analysis_dependencies_installed)
        self.training_analysis_page.set_installing(True)
        self._switch_workspace_page(PageId.LOGS)
        self._append_log(f"\n[分析依赖] {self.settings.python_executable} {' '.join(analysis_install_args())}\n")
        self.analysis_install_process.start(self.settings.python_executable, analysis_install_args())

    def _analysis_dependencies_installed(self, exit_code: int, _status) -> None:
        self.training_analysis_page.set_installing(False)
        self._refresh_analysis_dependencies()
        message = "分析依赖安装完成" if exit_code == 0 else f"分析依赖安装失败，退出码 {exit_code}"
        self._append_log(f"\n[分析依赖] {message}\n")
        self._show_toast(message)

    def _use_best_for_conversion(self) -> None:
        best = self.last_training_best
        if not best or not best.is_file():
            self._set_available_training_result(None)
            QMessageBox.warning(self, "best.pt 不存在", "最佳权重已被移动或删除，请重新选择训练记录。")
            return
        if self.last_training_yolo_type:
            index = self.yolo_combo.findText(self.last_training_yolo_type)
            if index >= 0:
                self.yolo_combo.setCurrentIndex(index)
        self.model_path_edit.setText(str(best))
        self._switch_workspace_page(PageId.CONVERT)
        self._on_model_selected(str(best))
        self._show_toast("已载入 best.pt 并开始解析，请确认设备与校准参数后再转换")

    def _start_conversion(self) -> None:
        device = self.device_combo.currentText()
        if device not in self.settings.prepared_devices:
            self.dialog_presenter.present(
                f"device-toolchain-required:{device}", "需要准备设备工具链",
                f"{device} 工具链尚未采用并验证。环境向导只处理所选设备；已有兼容版本可直接复用。",
                level="information", action_text="打开环境准备", on_action=self._open_environment_setup,
                is_stale=lambda: not self.isVisible(),
            )
            return
        try:
            request = self._build_request()
        except Exception as exc:
            QMessageBox.warning(self, "参数错误", str(exc)); return
        issues = self._preflight_check(request)
        blocking = [x for x in issues if not x.startswith(("提示", "风险"))]
        risks = [x for x in issues if x.startswith("风险")]
        if issues:
            self.command_preview_text.setPlainText("转换前检查：\n" + "\n".join(f"- {x}" for x in issues))
            self._switch_workspace_page(4)
        if blocking:
            self._show_toast("转换前检查未通过")
            self.dialog_presenter.present(
                f"conversion-preflight-blocked:{device}", "转换前检查未通过",
                "\n".join(f"• {item}" for item in blocking),
                level="warning", action_text="检查设备环境", on_action=self._open_environment_setup,
                is_stale=lambda: not self.isVisible(),
            )
            return
        if risks:
            answer = QMessageBox.warning(
                self,
                "INT8 量化风险",
                "\n".join(risks) + "\n\n是否仍要继续转换？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._show_toast("已取消低样本校准转换")
                return
        self.log_text.clear(); self._switch_workspace_page(5)
        self._set_busy(True); self.cancel_btn.setEnabled(True)
        self._set_stage("转换中")
        self._set_progress_busy("转换中...")
        self.statusBar().showMessage("转换运行中...")
        self.thread = QThread(self); self.worker = ConvertWorker(self.service, request)
        self.worker.moveToThread(self.thread); self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self._append_log); self.worker.finished.connect(self._conversion_finished); self.worker.failed.connect(self._conversion_failed)
        self.worker.finished.connect(self.thread.quit); self.worker.failed.connect(self.thread.quit); self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _append_log(self, text: str) -> None:
        self.log_text.moveCursor(QTextCursor.MoveOperation.End)
        self.log_text.insertPlainText(text)
        self.log_text.moveCursor(QTextCursor.MoveOperation.End)

    def _conversion_finished(self, result) -> None:
        self._set_busy(False); self.cancel_btn.setEnabled(False)
        self._finish_progress("转换完成")
        self._set_stage("完成")
        self.statusBar().showMessage(f"转换完成：{result.output_dir}")
        self._show_toast(f"转换完成：{result.output_dir}")
        self._conversion_next_target = "history"
        self.conversion_next_action.set_action("转换产物已保存", "可以从历史记录定位部署包或再次转换。", "查看历史记录", "storage_history")

    def _conversion_failed(self, message: str) -> None:
        self._set_busy(False); self.cancel_btn.setEnabled(False)
        self._hide_progress_later()
        self._set_stage("转换失败")
        self._append_log(f"\n失败：{message}\n"); self.statusBar().showMessage("转换失败")
        self._show_toast("转换失败，详情见日志")
        self._refresh_conversion_next_action()
        self.dialog_presenter.present(
            "conversion-task-failed", "设备模型转换失败",
            message + "\n\n详细命令输出已保留在任务日志中。",
            level="critical", action_text="检查设备环境", on_action=self._open_environment_setup,
            is_stale=lambda: not self.isVisible(),
        )

    def _cancel_task(self) -> None:
        self.service.cancel(); self.cancel_btn.setEnabled(False); self._set_stage("已请求取消"); self._append_log("\n正在取消任务...\n")


def run_app() -> int:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "MaixYoloConverter.Desktop"
            )
        except (AttributeError, OSError):
            pass
    app = QApplication([])
    app.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeMenuBar, True)
    app.setApplicationName("Maix YOLO Converter")
    app.setApplicationDisplayName("Maix YOLO Converter")
    icon_path = Path(__file__).parent / "assets" / "app_icon.ico"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow()
    if not app.windowIcon().isNull():
        win.setWindowIcon(app.windowIcon())
    win.show()
    return app.exec()
