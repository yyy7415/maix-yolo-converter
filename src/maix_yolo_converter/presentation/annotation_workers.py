from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from ..annotation.capabilities import AnnotationCapabilityProbe
from ..annotation.exporter import DatasetExportService, ExportCancelled


class TaskWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, task: Callable[[Callable[[int, int, str], None]], object]) -> None:
        super().__init__()
        self.task = task

    def run(self) -> None:
        try:
            self.finished.emit(self.task(self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportWorker(QObject):
    progress = Signal(object)
    finished = Signal(object)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, service: DatasetExportService, project) -> None:
        super().__init__()
        self.service = service
        self.project = project

    def run(self) -> None:
        try:
            self.finished.emit(self.service.export(self.project, self.progress.emit))
        except ExportCancelled as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))


class CapabilityProbeWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, probe: AnnotationCapabilityProbe) -> None:
        super().__init__()
        self.probe = probe

    def run(self) -> None:
        try:
            self.finished.emit(self.probe.probe())
        except Exception as exc:
            self.failed.emit(str(exc))
