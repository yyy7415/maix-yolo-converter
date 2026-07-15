from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from .config import Device, YoloType

TaskType = Literal["training", "conversion"]
MANIFEST_NAME = "workspace.json"


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value).strip("_") or "model"


@dataclass(frozen=True)
class RunLocation:
    workspace_root: Path
    task: TaskType
    yolo_type: YoloType
    sequence: int
    run_dir: Path
    device: Device | None = None

    @property
    def sequence_name(self) -> str:
        return f"{self.sequence:03d}"


class WorkspaceManager:
    def __init__(self, directory_name: str = "maix_yolo_workspace", managed_root: Path | None = None) -> None:
        self.directory_name = directory_name
        self.managed_root = Path(managed_root).resolve() if managed_root else None

    def find_existing_workspace(self, path: Path) -> Path | None:
        candidate = path if path.is_dir() else path.parent
        for parent in (candidate, *candidate.parents):
            if (parent / MANIFEST_NAME).is_file():
                return parent
        return None

    def workspace_root(self, model: str | Path, fallback_anchor: Path | None = None) -> Path:
        model_path = Path(model).expanduser()
        if model_path.exists():
            existing = self.find_existing_workspace(model_path.resolve())
            if existing:
                return existing
            resolved = model_path.resolve()
            model_dir = resolved.parent
            base = model_dir.parent if model_dir.name.lower() == "model_data" else model_dir
            legacy = base / self.directory_name / safe_name(resolved.stem)
            if (legacy / MANIFEST_NAME).is_file():
                return legacy
            if self.managed_root is not None:
                return self.managed_root / safe_name(resolved.stem)
            return base / self.directory_name / safe_name(resolved.stem)
        if self.managed_root is not None:
            return self.managed_root / safe_name(model_path.stem or str(model))
        anchor = (fallback_anchor or Path.cwd()).resolve()
        if anchor.is_file():
            anchor = anchor.parent
        if anchor.name.lower() == "model_data":
            anchor = anchor.parent
        return anchor / self.directory_name / safe_name(model_path.stem or str(model))

    def ensure_workspace(self, model: str | Path, fallback_anchor: Path | None = None) -> Path:
        root = self.workspace_root(model, fallback_anchor)
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / MANIFEST_NAME
        if not manifest.exists():
            data = {
                "workspace_version": 1,
                "model": str(model),
                "model_name": safe_name(Path(model).stem or str(model)),
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return root

    def _allocate(self, parent: Path, root: Path, task: TaskType, yolo_type: YoloType, device: Device | None) -> RunLocation:
        parent.mkdir(parents=True, exist_ok=True)
        existing = [int(path.name) for path in parent.iterdir() if path.is_dir() and path.name.isdigit()]
        sequence = max(existing, default=0) + 1
        while True:
            run_dir = parent / f"{sequence:03d}"
            try:
                run_dir.mkdir()
                return RunLocation(root, task, yolo_type, sequence, run_dir, device)
            except FileExistsError:
                sequence += 1

    def _next_sequence(self, parent: Path) -> int:
        if not parent.exists():
            return 1
        existing = [int(path.name) for path in parent.iterdir() if path.is_dir() and path.name.isdigit()]
        return max(existing, default=0) + 1

    def preview_training(self, model: str | Path, yolo_type: YoloType, fallback_anchor: Path | None = None) -> Path:
        root = self.workspace_root(model, fallback_anchor)
        parent = root / "training" / yolo_type
        return parent / f"{self._next_sequence(parent):03d}"

    def preview_conversion(self, model: str | Path, device: Device, yolo_type: YoloType) -> Path:
        root = self.workspace_root(model)
        parent = root / "conversion" / device / yolo_type
        return parent / f"{self._next_sequence(parent):03d}"

    def allocate_training(self, model: str | Path, yolo_type: YoloType, fallback_anchor: Path | None = None) -> RunLocation:
        root = self.ensure_workspace(model, fallback_anchor)
        return self._allocate(root / "training" / yolo_type, root, "training", yolo_type, None)

    def allocate_continuation(self, parent_run: Path, yolo_type: YoloType) -> RunLocation:
        root = self.find_existing_workspace(parent_run.resolve())
        if root is None:
            raise ValueError(f"父训练运行不属于受管工作区：{parent_run}")
        return self._allocate(root / "training" / yolo_type, root, "training", yolo_type, None)

    def allocate_conversion(self, model: str | Path, device: Device, yolo_type: YoloType) -> RunLocation:
        root = self.ensure_workspace(model)
        return self._allocate(root / "conversion" / device / yolo_type, root, "conversion", yolo_type, device)

    def training_runs(self, workspace_root: Path, yolo_type: YoloType) -> list[Path]:
        parent = workspace_root / "training" / yolo_type
        if not parent.exists():
            return []
        return sorted((path for path in parent.iterdir() if path.is_dir() and path.name.isdigit()), reverse=True)
