from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..onnx_utils import parse_onnx
from ..pt_utils import parse_pt
from ..training import TrainingRequest, TrainingService
from ..workflow import ConversionRequest, ConverterService
from ..pretrained_models import PretrainedModelManager
from ..storage_cleanup import CleanupPlan, CleanupToken, StorageCleanupService
from ..dataset_merge import DatasetMergePlan, DatasetMergeService


class ParseWorker(QObject):
    finished = Signal(str, object)
    failed = Signal(str)

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def run(self) -> None:
        try:
            suffix = self.path.suffix.lower()
            if suffix == ".onnx":
                self.finished.emit("onnx", parse_onnx(self.path))
            elif suffix == ".pt":
                self.finished.emit("pt", parse_pt(self.path))
            else:
                raise ValueError("仅支持 .onnx / .pt")
        except Exception as exc:
            self.failed.emit(str(exc))


class ConvertWorker(QObject):
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: ConverterService, request: ConversionRequest) -> None:
        super().__init__()
        self.service = service
        self.request = request

    def run(self) -> None:
        try:
            self.finished.emit(self.service.convert(self.request, self.log.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class TrainWorker(QObject):
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: TrainingService, request: TrainingRequest) -> None:
        super().__init__()
        self.service = service
        self.request = request

    def run(self) -> None:
        try:
            self.finished.emit(self.service.train(self.request, self.log.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelPrepareWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: PretrainedModelManager, yolo_type: str) -> None:
        super().__init__()
        self.manager = manager
        self.yolo_type = yolo_type

    def run(self) -> None:
        try:
            self.finished.emit(self.manager.prepare(self.yolo_type, self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class StorageCleanupScanWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: StorageCleanupService) -> None:
        super().__init__()
        self.service = service
        self.token = CleanupToken()

    def cancel(self) -> None:
        self.token.cancel()

    def run(self) -> None:
        try:
            self.finished.emit(self.service.scan(token=self.token))
        except Exception as exc:
            self.failed.emit(str(exc))


class StorageCleanupWorker(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: StorageCleanupService, plan: CleanupPlan, selected_items: list[str]) -> None:
        super().__init__()
        self.service = service
        self.plan = plan
        self.selected_items = selected_items
        self.token = CleanupToken()

    def cancel(self) -> None:
        self.token.cancel()

    def run(self) -> None:
        try:
            result = self.service.execute(self.plan, self.selected_items, self.progress.emit, self.token)
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class DatasetMergePlanWorker(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, service: DatasetMergeService, base_yaml: Path, addition_yaml: Path) -> None:
        super().__init__()
        self.service = service
        self.base_yaml = base_yaml
        self.addition_yaml = addition_yaml

    def cancel(self) -> None:
        self.service.cancel()

    def run(self) -> None:
        try:
            self.finished.emit(self.service.build_plan(self.base_yaml, self.addition_yaml, self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class DatasetMergeWorker(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self, service: DatasetMergeService, plan: DatasetMergePlan, parent_record_ids: tuple[str, ...]
    ) -> None:
        super().__init__()
        self.service = service
        self.plan = plan
        self.parent_record_ids = parent_record_ids

    def cancel(self) -> None:
        self.service.cancel()

    def run(self) -> None:
        try:
            self.finished.emit(self.service.execute(self.plan, self.progress.emit, self.parent_record_ids))
        except Exception as exc:
            self.failed.emit(str(exc))
