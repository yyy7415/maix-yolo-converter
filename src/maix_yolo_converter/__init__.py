"""MaixCAM / MaixCAM2 YOLO model converter."""

import os
from pathlib import Path

from .storage import ProjectStorageLayout, configure_runtime_environment


def _bootstrap_storage() -> None:
    package_project = Path(__file__).resolve().parents[2]
    project = Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or package_project)
    data_root = os.environ.get("MAIX_YOLO_DATA_ROOT") or None
    configure_runtime_environment(ProjectStorageLayout.from_project(project, data_root))


_bootstrap_storage()

__version__ = "0.1.0"
