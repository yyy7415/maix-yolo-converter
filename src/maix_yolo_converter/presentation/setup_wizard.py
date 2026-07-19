from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import AppSettings, Device, save_settings
from ..environment_probe import EnvironmentProbe, environment_ready_for
from ..environment_service import EnvironmentProbeService
from ..python_environment import PYTHON_INSTALL_GUIDE, PythonEnvironmentService, inspect_python
from ..setup_models import EnvironmentSnapshot, SetupCancellationToken, SetupPlan, SetupProgress
from ..storage import ProjectStorageLayout
from ..toolchain_setup import ToolchainManifestRegistry, ToolchainSetupService
from .notifications import DialogPresenter


DOCKER_INSTALL_GUIDE = "https://docs.docker.com/desktop/setup/install/windows-install/"
WSL_INSTALL_GUIDE = "https://learn.microsoft.com/windows/wsl/install"


class ProbeWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, probe: EnvironmentProbeService) -> None:
        super().__init__()
        self.probe = probe

    @Slot()
    def run(self) -> None:
        try:
            self.finished.emit(self.probe.probe())
        except Exception as exc:
            self.failed.emit(str(exc))


class PythonSetupWorker(QObject):
    progress = Signal(object)
    log = Signal(str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, service: PythonEnvironmentService, base_python: Path) -> None:
        super().__init__()
        self.service = service
        self.base_python = base_python
        self.token = SetupCancellationToken()

    @Slot()
    def run(self) -> None:
        try:
            path = self.service.create(self.base_python, self.token, self.progress.emit, self.log.emit)
            self.finished.emit(str(path))
        except Exception as exc:
            self.failed.emit(str(exc))

    def cancel(self) -> None:
        self.token.cancel()


class ToolchainSetupWorker(QObject):
    progress = Signal(object)
    log = Signal(str)
    finished = Signal(object)

    def __init__(self, service: ToolchainSetupService, plan: SetupPlan, offline: dict[Device, Path]) -> None:
        super().__init__()
        self.service = service
        self.plan = plan
        self.offline = offline
        self.token = SetupCancellationToken()

    @Slot()
    def run(self) -> None:
        self.finished.emit(self.service.prepare(self.plan, self.token, self.progress.emit, self.log.emit, self.offline))

    def cancel(self) -> None:
        self.token.cancel()


class EnvironmentSetupDialog(QDialog):
    setupCompleted = Signal(object)
    probeCompleted = Signal(object)

    def __init__(
        self,
        layout: ProjectStorageLayout,
        settings: AppSettings,
        settings_path: Path,
        parent: QWidget | None = None,
        presenter: DialogPresenter | None = None,
    ) -> None:
        super().__init__(parent)
        self.layout = layout
        self.settings = settings
        self.settings_path = settings_path
        self.registry = ToolchainManifestRegistry()
        self.toolchain_service = ToolchainSetupService(layout, settings, self.registry, settings_path)
        self.python_service = PythonEnvironmentService(layout)
        self.snapshot: EnvironmentSnapshot | None = None
        self.plan: SetupPlan | None = None
        self.offline_packages: dict[Device, Path] = {}
        self.thread: QThread | None = None
        self.worker: QObject | None = None
        self.presenter = presenter
        self._probe_scheduled = False
        self._announced_candidates: set[str] = set()
        self.setWindowTitle("环境准备向导")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumSize(820, 620)
        self.resize(960, 720)
        self.setModal(True)
        self._build_ui()

    @property
    def is_busy(self) -> bool:
        return bool(self.thread and self.thread.isRunning())

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        title = QLabel("先准备环境，再开始转换")
        title.setObjectName("HomeTitle")
        subtitle = QLabel("检测并复用兼容环境 → 选择设备 → 按需修复环境 → 准备对应工具链 → 验证")
        subtitle.setWordWrap(True); subtitle.setObjectName("HomeSubtitle")
        root.addWidget(title); root.addWidget(subtitle)
        self.steps_label = QLabel("1/4  检测环境")
        self.steps_label.setObjectName("SectionEyebrow")
        root.addWidget(self.steps_label)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._probe_page())
        self.stack.addWidget(self._device_page())
        self.stack.addWidget(self._progress_page())
        self.stack.addWidget(self._result_page())
        root.addWidget(self.stack, 1)
        footer = QHBoxLayout()
        self.back_btn = QPushButton("上一步"); self.back_btn.clicked.connect(self._back)
        self.next_btn = QPushButton("重新检测"); self.next_btn.setObjectName("PrimaryButton"); self.next_btn.clicked.connect(self._next)
        self.cancel_btn = QPushButton("关闭"); self.cancel_btn.clicked.connect(self._cancel_or_close)
        footer.addWidget(self.back_btn); footer.addStretch(1); footer.addWidget(self.cancel_btn); footer.addWidget(self.next_btn)
        root.addLayout(footer)
        self._set_step(0)

    def _probe_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.probe_summary = QPlainTextEdit(); self.probe_summary.setReadOnly(True)
        self.probe_summary.setPlaceholderText("正在检测 Python、Docker、WSL2、磁盘和已有工具链...")
        layout.addWidget(self.probe_summary, 1)
        actions = QHBoxLayout()
        python_guide = QPushButton("Python 3.10+ 官方教程")
        python_guide.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(PYTHON_INSTALL_GUIDE)))
        docker_guide = QPushButton("Docker Desktop 官方教程")
        docker_guide.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(DOCKER_INSTALL_GUIDE)))
        wsl_guide = QPushButton("WSL2 官方教程")
        wsl_guide.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(WSL_INSTALL_GUIDE)))
        self.choose_python_btn = QPushButton("选择 python.exe"); self.choose_python_btn.clicked.connect(self._choose_python)
        self.repair_python_btn = QPushButton("创建/修复项目转换环境"); self.repair_python_btn.clicked.connect(self._prepare_python)
        recheck_btn = QPushButton("重新检测"); recheck_btn.clicked.connect(self._start_probe)
        for button in (python_guide, docker_guide, wsl_guide, self.choose_python_btn, self.repair_python_btn, recheck_btn):
            actions.addWidget(button)
        layout.addLayout(actions)
        return page

    def _device_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        note = QLabel("请选择实际要部署的设备。应用不会替你选择，也不会下载未选择设备的工具链。")
        note.setWordWrap(True); layout.addWidget(note)
        self.maixcam_check = self._device_card(
            layout, "MaixCAM", "SOPHGO tpu-mlir 1.28.1 / cv181x", "约 12 GiB 下载，约 15 GiB 展开",
        )
        self.maixcam2_check = self._device_card(
            layout, "MaixCAM2", "AXERA Pulsar2 6.0 / AX620E", "约 5.1 GiB 下载，约 25 GiB 展开",
        )
        self.plan_text = QPlainTextEdit(); self.plan_text.setReadOnly(True); self.plan_text.setMaximumHeight(180)
        layout.addWidget(self.plan_text)
        self.command_text = QPlainTextEdit(); self.command_text.setReadOnly(True); self.command_text.setMaximumHeight(92)
        self.command_text.setPlaceholderText("选择设备后显示对应官方准备命令")
        layout.addWidget(self.command_text)
        self.maixcam_check.stateChanged.connect(self._selection_changed)
        self.maixcam2_check.stateChanged.connect(self._selection_changed)
        if self.settings.preferred_device == "MaixCAM":
            self.maixcam_check.setChecked(True)
        elif self.settings.preferred_device == "MaixCAM2":
            self.maixcam2_check.setChecked(True)
        actions = QHBoxLayout()
        self.offline_btn = QPushButton("导入所选设备离线包"); self.offline_btn.clicked.connect(self._select_offline)
        self.official_btn = QPushButton("查看所选设备官方教程"); self.official_btn.clicked.connect(self._open_device_guide)
        copy_btn = QPushButton("复制准备命令"); copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.command_text.toPlainText()))
        actions.addWidget(self.offline_btn); actions.addWidget(self.official_btn); actions.addWidget(copy_btn); actions.addStretch(1)
        layout.addLayout(actions); layout.addStretch(1)
        return page

    @staticmethod
    def _device_card(layout: QVBoxLayout, title: str, backend: str, size: str) -> QCheckBox:
        box = QCheckBox(f"{title}    {backend}\n{size}")
        box.setObjectName("SetupDeviceChoice")
        box.setMinimumHeight(68)
        layout.addWidget(box)
        return box

    def _progress_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.action_label = QLabel("等待开始"); self.action_label.setWordWrap(True); layout.addWidget(self.action_label)
        self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 0); layout.addWidget(self.progress_bar)
        self.log_text = QPlainTextEdit(); self.log_text.setReadOnly(True); layout.addWidget(self.log_text, 1)
        return page

    def _result_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.result_title = QLabel("环境检查完成"); self.result_title.setObjectName("HomeTitle")
        self.result_text = QPlainTextEdit(); self.result_text.setReadOnly(True)
        layout.addWidget(self.result_title); layout.addWidget(self.result_text, 1)
        return page

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.snapshot is None and not self.is_busy and not self._probe_scheduled:
            self._probe_scheduled = True
            self.probe_summary.setPlainText("正在检测，请稍候...")
            QTimer.singleShot(0, self._start_probe)

    def _set_step(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        labels = ("1/4  检测环境", "2/4  选择设备与确认下载", "3/4  后台准备与验证", "4/4  环境结果")
        self.steps_label.setText(labels[index])
        self.back_btn.setEnabled(index > 0 and index < 3 and not self.is_busy)
        self.next_btn.setText(("选择设备", "准备所选工具链", "运行中", "完成")[index])
        self.next_btn.setEnabled(index != 2 or not self.is_busy)

    def _start_probe(self) -> None:
        self._probe_scheduled = False
        if self.is_busy:
            return
        self.probe_summary.setPlainText("正在检测，请稍候...")
        self._start_worker(ProbeWorker(EnvironmentProbeService(self.layout, self.settings)), self._probe_finished, self._failed)

    def _probe_finished(self, canonical_snapshot) -> None:
        snapshot: EnvironmentSnapshot = EnvironmentProbe._to_legacy(canonical_snapshot)
        self.canonical_snapshot = canonical_snapshot
        self.snapshot = snapshot
        self.probeCompleted.emit(canonical_snapshot)
        python = snapshot.python
        lines = [
            f"Windows：{snapshot.windows_version}",
            f"GUI 当前 Python：{snapshot.gui_python_path}",
            f"PT/ONNX 转换 Python：{python.version + ' / ' + str(python.path) if python else '缺少 64 位 Python 3.10+'}",
            f"训练/SAM2 Python：{snapshot.training_python_path if snapshot.training_python_path.is_file() else '未配置'}",
            f"转换环境：{'已就绪' if snapshot.conversion_environment_ready else '待处理'}  {snapshot.conversion_environment_path}",
            f"环境模式：{'复用现有兼容环境' if snapshot.conversion_environment_mode == 'adopted' else '项目独立环境'}",
            f"Docker Desktop：{'已运行 ' + snapshot.docker_version if snapshot.docker_running else ('未启动' if snapshot.docker_installed else '未安装')}",
            f"WSL2：{'可用' if snapshot.wsl2_ready else '未确认'}",
            f"Docker 数据位置：{snapshot.docker_data_path or '无法确定，请在 Docker Desktop 设置中确认'}",
            f"GPU（可选）：{snapshot.gpu_summary}", "",
        ]
        for device in ("MaixCAM", "MaixCAM2"):
            status = snapshot.toolchains[device]
            unselected = self.settings.preferred_device in {"MaixCAM", "MaixCAM2"} and self.settings.preferred_device != device
            label = {
                "verified": "已验证可用",
                "first_conversion": "兼容，首次转换时最终验证",
                "compatible": "兼容，待采用",
                "unselected": "未选择，不影响当前任务",
                "unsupported": "不兼容",
                "missing": "未准备",
            }.get(status.state, "已就绪" if status.ready else "待准备")
            if unselected:
                label = "未选择，不影响当前任务"
            lines.append(f"{device}：{label} {status.container} {status.version} {status.detail}".strip())
            if not unselected and status.state == "compatible" and status.container:
                self._announce_candidate(device, status)
        lines.extend(("", "分阶段能力：", *(f"- {name}：{state}" for name, state in snapshot.stage_status.items())))
        if snapshot.runtime_modules is not None:
            lines.append("")
            lines.append("转换 Python 模块：")
            for group, items in snapshot.runtime_modules.groups.items():
                missing = [item.requirement.import_name for item in items if not item.available]
                lines.append(f"- {group}：{'可用' if not missing else '缺少 ' + '、'.join(missing)}")
        annotation = snapshot.annotation_capabilities
        if annotation is not None:
            lines.extend((
                "",
                f"自动标注 Python：{annotation.python_executable or '未配置训练/SAM2 Python'}",
                "自动标注能力（不影响纯转换）：",
                *(f"- {item.label}：{item.state_label} · {item.role}" for item in annotation.capabilities.values()),
                "  深度验证需进入标注页手动触发；本次快速检测不会加载模型或联网。",
            ))
        if snapshot.issues:
            lines.extend(("", "需要处理：", *(f"- {item}" for item in snapshot.issues)))
        self.probe_summary.setPlainText("\n".join(lines))
        self._finish_worker()
        self._set_step(0)

    def _announce_candidate(self, device: Device, status) -> None:
        key = f"toolchain-candidate:{device}:{status.fingerprint or status.container}"
        if key in self._announced_candidates:
            return
        self._announced_candidates.add(key)
        if self.presenter is None:
            return
        action = "直接采用现有容器" if status.mount_safe else "使用本地镜像创建应用专用容器"
        self.presenter.present(
            key,
            f"发现兼容的 {device} 工具链",
            f"容器：{status.container}\n镜像：{status.image}\n版本：{status.version or '版本未知'}\n"
            f"状态：{status.detail}\n\n下一步可选择“{action}”；不会重新下载镜像或修改原容器。",
            level="information",
            action_text="转到设备选择",
            on_action=lambda d=device: self._focus_candidate(d),
            is_stale=lambda: not self.isVisible(),
        )

    def _focus_candidate(self, device: Device) -> None:
        if not self.isVisible():
            return
        (self.maixcam_check if device == "MaixCAM" else self.maixcam2_check).setChecked(True)
        self._set_step(1)
        self.raise_()
        self.activateWindow()

    def _choose_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 64 位 Python 3.10+", "", "python.exe (python.exe);;所有文件 (*)")
        if not path:
            return
        checked = inspect_python(path, "手动选择")
        if not checked.valid:
            QMessageBox.warning(self, "Python 不兼容", checked.detail)
            return
        if not checked.runtime_ready:
            QMessageBox.information(self, "环境依赖不完整", checked.detail + "\n可点击“创建/修复项目转换环境”使用它作为基础 Python。")
        self.settings.conversion_python_executable = str(checked.path)
        state = dict(self.settings.setup_state)
        state["runtime"] = {
            "conversion_environment_mode": "adopted",
            "conversion_python_source": "手动选择",
            "python_version": checked.version,
            "torch_version": checked.torch_version,
            "cuda_available": checked.cuda_available,
            "cuda_devices": list(checked.cuda_devices),
        }
        self.settings.setup_state = state
        if not self.settings.python_executable and checked.cuda_available:
            self.settings.python_executable = str(checked.path)
        save_settings(self.settings, self.settings_path)
        self._start_probe()

    def _prepare_python(self) -> None:
        base = self.snapshot.python.path if self.snapshot and self.snapshot.python else None
        if base is None:
            QMessageBox.information(self, "需要 Python 3.10+", "请先安装 64 位 Python 3.10 或更高版本，或选择 python.exe。")
            return
        self._set_step(2); self.log_text.clear(); self.action_label.setText("正在创建项目转换环境")
        worker = PythonSetupWorker(self.python_service, base)
        worker.progress.connect(self._progress)
        worker.log.connect(self.log_text.appendPlainText)
        self._start_worker(worker, self._python_finished, self._failed)

    def _python_finished(self, path: str) -> None:
        self.settings.conversion_python_executable = path
        state = dict(self.settings.setup_state)
        runtime = dict(state.get("runtime") or {})
        runtime.update({
            "conversion_environment_mode": "managed",
            "conversion_python_source": "项目转换环境",
        })
        state["runtime"] = runtime
        self.settings.setup_state = state
        save_settings(self.settings, self.settings_path)
        self._finish_worker(); self._set_step(0); self._start_probe()

    def _selected_devices(self) -> tuple[Device, ...]:
        selected: list[Device] = []
        if self.maixcam_check.isChecked(): selected.append("MaixCAM")
        if self.maixcam2_check.isChecked(): selected.append("MaixCAM2")
        return tuple(selected)

    def _selection_changed(self, _state: int = 0) -> None:
        commands: list[str] = []
        if self.maixcam_check.isChecked():
            commands.extend(("# 自动准备已测试版本", "docker pull sophgo/tpuc_dev:v3.2", "docker load -i tpuc_dev_v3.2.tar"))
        if self.maixcam2_check.isChecked():
            commands.extend(("# 自动准备已测试版本", "docker load -i ax_pulsar2_6.0.tar.gz"))
        self.command_text.setPlainText("\n".join(commands))
        if self.snapshot is not None:
            self._build_plan()

    def _build_plan(self) -> SetupPlan | None:
        if self.snapshot is None:
            return None
        plan = self.toolchain_service.build_plan(self._selected_devices(), self.snapshot)
        lines = [f"数据目录：{plan.data_root}", f"Docker 数据：{plan.docker_data_path or '未确定'}"]
        lines.extend(f"{item.device}：{item.description}；预计下载 {item.download_bytes / 2**30:.1f} GiB" for item in plan.items)
        lines.append(f"合计预计下载：{plan.total_download_bytes / 2**30:.1f} GiB")
        if plan.blockers:
            lines.extend(("", "阻断项：", *(f"- {item}" for item in plan.blockers)))
        self.plan_text.setPlainText("\n".join(lines))
        return plan

    def _prepare_toolchains(self) -> None:
        plan = self._build_plan()
        if plan is None or plan.blockers:
            QMessageBox.warning(self, "暂时无法准备", "\n".join(plan.blockers if plan else ("请先完成检测",)))
            return
        if plan.requires_download:
            answer = QMessageBox.question(
                self, "确认大文件下载",
                f"仅准备所选设备。\n预计下载 {plan.total_download_bytes / 2**30:.1f} GiB，"
                f"至少需要 {plan.required_free_bytes / 2**30:.1f} GiB 可用空间。\n\n是否开始？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.plan = plan; self.log_text.clear(); self._set_step(2)
        worker = ToolchainSetupWorker(self.toolchain_service, plan, self.offline_packages)
        worker.progress.connect(self._progress); worker.log.connect(self.log_text.appendPlainText)
        self._start_worker(worker, self._toolchain_finished, self._failed)

    def _toolchain_finished(self, result) -> None:
        self._finish_worker()
        if not result.success:
            self.result_title.setText("环境准备未完成")
            self.result_text.setPlainText(result.error + (f"\n日志：{result.log_path}" if result.log_path else ""))
            self._set_step(3)
            if self.presenter is not None:
                self.presenter.present(
                    "toolchain-setup-failed", "设备工具链准备失败", result.error,
                    level="critical", action_text="返回设备选择", on_action=lambda: self._set_step(1),
                    is_stale=lambda: not self.isVisible(),
                )
            return
        selected = self._selected_devices()
        self.settings.preferred_device = selected[0] if len(selected) == 1 else self.settings.preferred_device
        save_settings(self.settings, self.settings_path)
        lines = ["Python 转换环境：" + str(self.layout.converter_env)]
        for device, status in result.statuses.items():
            mode = "已测试版本" if status.compatibility == "tested" else "已验证复用兼容版本"
            lines.append(
                f"{device}：{status.version}（{mode}）\n"
                f"  容器：{status.container}\n  镜像：{status.image}\n"
                f"  挂载：{self.registry.get(device).mount_target}\n  验证：{status.validated_at}"
            )
        lines.append(f"安装清单 SHA-256：{self.registry.manifest_hash}")
        lines.append(f"日志：{result.log_path}")
        self.result_title.setText("环境已就绪")
        self.result_text.setPlainText("\n\n".join(lines))
        self._set_step(3)
        self.setupCompleted.emit(result)

    def _progress(self, item: SetupProgress) -> None:
        self.action_label.setText(item.message + (f"\n{item.current_item}" if item.current_item else ""))
        if item.total_bytes:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(min(1000, int(item.completed_bytes * 1000 / item.total_bytes)))
        else:
            self.progress_bar.setRange(0, 0)

    def _select_offline(self) -> None:
        selected = self._selected_devices()
        if len(selected) != 1:
            QMessageBox.information(self, "选择一个设备", "导入离线包前请只勾选一个设备。")
            return
        path, _ = QFileDialog.getOpenFileName(self, f"选择 {selected[0]} 官方离线工具链包")
        if path:
            self.offline_packages[selected[0]] = Path(path)
            self.plan_text.setPlainText(f"已选择离线包：{path}\n执行时仍会校验官方 SHA-256。")

    def _open_device_guide(self) -> None:
        selected = self._selected_devices()
        if not selected:
            QMessageBox.information(self, "选择设备", "请先选择一个设备。")
            return
        QDesktopServices.openUrl(QUrl(self.registry.get(selected[0]).official_guide))

    def _next(self) -> None:
        index = self.stack.currentIndex()
        if index == 0:
            if self.snapshot is None:
                self._start_probe()
            else:
                self._set_step(1); self._build_plan()
        elif index == 1:
            self._prepare_toolchains()
        elif index == 3:
            self.accept()

    def _back(self) -> None:
        if self.stack.currentIndex() == 1:
            self._set_step(0)

    def _cancel_or_close(self) -> None:
        if self.is_busy and hasattr(self.worker, "cancel"):
            self.worker.cancel()  # type: ignore[attr-defined]
            self.action_label.setText("正在安全取消，当前原子操作完成后退出...")
        else:
            self.reject()

    def reject(self) -> None:
        if self.is_busy and hasattr(self.worker, "cancel"):
            self.worker.cancel()  # type: ignore[attr-defined]
            self.action_label.setText("正在安全取消...")
            return
        super().reject()

    def _start_worker(self, worker: QObject, finished, failed=None) -> None:
        thread = QThread(self)
        self.thread = thread; self.worker = worker; worker.moveToThread(thread)
        thread.started.connect(worker.run)  # type: ignore[attr-defined]
        worker.finished.connect(finished)  # type: ignore[attr-defined]
        worker.finished.connect(thread.quit)  # type: ignore[attr-defined]
        if failed is not None and hasattr(worker, "failed"):
            worker.failed.connect(failed)  # type: ignore[attr-defined]
            worker.failed.connect(thread.quit)  # type: ignore[attr-defined]
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._thread_finished(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start(); self._set_step(self.stack.currentIndex())

    def _finish_worker(self) -> None:
        # References are cleared only after QThread has actually stopped.
        pass

    def _thread_finished(self, thread: QThread) -> None:
        if self.thread is thread:
            self.thread = None; self.worker = None
            self._set_step(self.stack.currentIndex())

    def _failed(self, message: str) -> None:
        self._finish_worker()
        self.result_title.setText("环境准备失败")
        self.result_text.setPlainText(message + "\n\n已下载缓存会保留以便重试；不会删除既有镜像、容器或用户文件。")
        self._set_step(3)
        if self.presenter is not None:
            self.presenter.present(
                "environment-worker-failed", "环境检测或准备失败", message,
                level="critical", action_text="重新检测", on_action=self._start_probe,
                is_stale=lambda: not self.isVisible(),
            )
