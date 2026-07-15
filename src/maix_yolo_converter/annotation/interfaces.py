from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from .models import AnnotationProject, ClassSpec, Detection, ImageRecord, ReviewFinding


CancelCheck = Callable[[], bool]
ProgressCallback = Callable[[int, int, str], None]


class DetectionBackend(Protocol):
    def detect(self, image_path: Path, classes: Sequence[ClassSpec]) -> list[Detection]: ...


class ReferenceFilterBackend(Protocol):
    def filter(
        self, image_path: Path, detections: Sequence[Detection], classes: Sequence[ClassSpec]
    ) -> list[Detection]: ...


class VisionApiBackend(Protocol):
    def suggest_classes(self, image_paths: Sequence[Path]) -> list[dict[str, str]]: ...

    def review_image(
        self, image_path: Path, record: ImageRecord, classes: Sequence[ClassSpec]
    ) -> list[ReviewFinding]: ...


class DatasetExporter(Protocol):
    def export(self, project: AnnotationProject) -> Path: ...

