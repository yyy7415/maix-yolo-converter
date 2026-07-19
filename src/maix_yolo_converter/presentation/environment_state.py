from __future__ import annotations

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..environment_models import EnvironmentSnapshot, ProbePolicy
from ..environment_service import EnvironmentProbeService
from ..environment_probe import EnvironmentProbe
from ..storage import ProjectStorageLayout
from ..config import AppSettings
from ..config import save_settings


class EnvironmentProbeWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: EnvironmentProbeService, policy: ProbePolicy) -> None:
        super().__init__()
        self.service = service
        self.policy = policy

    @Slot()
    def run(self) -> None:
        try:
            self.finished.emit(self.service.probe(self.policy))
        except Exception as exc:
            self.failed.emit(str(exc))


class EnvironmentStateStore(QObject):
    """Shared state boundary; pages never probe Python or Docker themselves."""

    snapshotChanged = Signal(object)
    probeFailed = Signal(str)

    def __init__(self, layout: ProjectStorageLayout, settings: AppSettings, settings_path=None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.layout = layout
        self.settings = settings
        self.settings_path = settings_path
        self.snapshot: EnvironmentSnapshot | None = None
        self.legacy_snapshot = None
        self.thread: QThread | None = None
        self.worker: EnvironmentProbeWorker | None = None
        self._closing = False
        # Loading is read-only and gives pages a consistent last-known view
        # before the user explicitly requests a fresh probe.
        try:
            self.snapshot = EnvironmentProbeService(self.layout, self.settings).load_last()
            if self.snapshot is not None:
                self.legacy_snapshot = EnvironmentProbe._to_legacy(self.snapshot)
        except Exception:
            self.snapshot = None

    @property
    def busy(self) -> bool:
        return bool(self.thread and self.thread.isRunning())

    def publish(self, snapshot: EnvironmentSnapshot) -> None:
        if self._closing:
            return
        self.snapshot = snapshot
        self.legacy_snapshot = EnvironmentProbe._to_legacy(snapshot)
        if self.settings_path is not None:
            save_settings(self.settings, self.settings_path)
        self.snapshotChanged.emit(snapshot)

    def refresh(self, policy: ProbePolicy | None = None) -> None:
        if self.busy or self._closing:
            return
        thread = QThread(self)
        selected_policy = policy or ProbePolicy(**{
            key: bool(value) for key, value in dict(self.settings.environment_probe_policy or {}).items()
            if key in ProbePolicy.__dataclass_fields__
        })
        worker = EnvironmentProbeWorker(EnvironmentProbeService(self.layout, self.settings), selected_policy)
        self.thread, self.worker = thread, worker
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self.publish)
        worker.failed.connect(self.probeFailed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._clear_thread)
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def cancel(self) -> None:
        """Stop accepting results from an in-flight probe.

        Probe subprocesses have bounded timeouts; requesting interruption
        keeps Qt responsive while allowing the current read-only probe to
        finish safely.  No Docker/Python mutation is performed here.
        """
        self._closing = True
        if self.thread is not None and self.thread.isRunning():
            self.thread.requestInterruption()

    def close(self) -> None:
        self.cancel()
        thread = self.thread
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait(15000)

    @Slot()
    def _clear_thread(self) -> None:
        self.thread = None
        self.worker = None
