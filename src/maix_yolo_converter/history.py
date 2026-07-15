from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .storage import ProjectStorageLayout


HistoryTaskType = Literal["dataset", "training", "conversion"]
RECORD_FILENAME = "run_record.json"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def default_history_index_path() -> Path:
    return ProjectStorageLayout.current().history_index


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class HistoryRecord:
    task_type: HistoryTaskType
    display_name: str
    output_dir: str
    record_id: str = field(default_factory=lambda: uuid4().hex)
    schema_version: int = 1
    status: str = "completed"
    created_at: str = field(default_factory=_now)
    completed_at: str = field(default_factory=_now)
    data_yaml: str = ""
    train_model: str = ""
    best_pt: str = ""
    device: str = ""
    yolo_type: str = ""
    primary_artifact: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    parent_record_id: str = ""
    parent_run: str = ""
    source_checkpoint: str = ""
    source_epoch: int = 0
    actual_epochs: int = 0
    target_total_epochs: int = 0
    additional_epochs: int = 0
    parent_record_ids: list[str] = field(default_factory=list)
    source_datasets: list[str] = field(default_factory=list)
    dataset_mode: str = ""

    @property
    def record_path(self) -> Path:
        return Path(self.output_dir) / RECORD_FILENAME

    @classmethod
    def load(cls, path: Path) -> "HistoryRecord":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> Path:
        _atomic_json(self.record_path, asdict(self))
        return self.record_path


class HistoryRegistry:
    """Small durable index; run-local manifests remain the source of truth."""

    def __init__(self, index_path: Path | None = None, roots: list[Path] | None = None) -> None:
        self.index_path = index_path or default_history_index_path()
        self.roots = [Path(item).resolve() for item in (roots or [])]
        self.record_paths: list[Path] = []
        self.hidden_ids: set[str] = set()
        self._load_index()

    def _load_index(self) -> None:
        if not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.roots.extend(Path(item).resolve() for item in data.get("roots", []))
            self.record_paths = [Path(item) for item in data.get("records", [])]
            self.hidden_ids = set(data.get("hidden_ids", []))
        except (OSError, ValueError, TypeError):
            self.record_paths = []
            self.hidden_ids = set()
        self.roots = list(dict.fromkeys(self.roots))

    def _save_index(self) -> None:
        _atomic_json(self.index_path, {
            "schema_version": 1,
            "roots": [str(path) for path in self.roots],
            "records": [str(path) for path in self.record_paths],
            "hidden_ids": sorted(self.hidden_ids),
        })

    def add_root(self, root: Path) -> None:
        resolved = root.resolve()
        if resolved not in self.roots:
            self.roots.append(resolved)
            self._save_index()

    def register(self, record: HistoryRecord) -> HistoryRecord:
        path = record.save().resolve()
        if path not in self.record_paths:
            self.record_paths.append(path)
        self.add_root(Path(record.output_dir).resolve().parent)
        self._save_index()
        return record

    def create_success(
        self, task_type: HistoryTaskType, display_name: str, output_dir: Path, **values: Any
    ) -> HistoryRecord:
        record = HistoryRecord(task_type, display_name, str(output_dir.resolve()), **values)
        return self.register(record)

    def scan(self) -> list[HistoryRecord]:
        candidates = set(path.resolve() for path in self.record_paths if path.is_file())
        for root in self.roots:
            if root.is_dir():
                candidates.update(path.resolve() for path in root.rglob(RECORD_FILENAME))
        self.record_paths = sorted(candidates)
        records: list[HistoryRecord] = []
        for path in self.record_paths:
            try:
                record = HistoryRecord.load(path)
                if record.record_id not in self.hidden_ids:
                    records.append(record)
            except (OSError, ValueError, TypeError):
                continue
        self._save_index()
        return sorted(records, key=lambda item: item.completed_at, reverse=True)

    def import_legacy(self, root: Path) -> list[HistoryRecord]:
        """Create manifests for old completed artifacts without changing their payload files."""
        self.add_root(root)
        known_dirs = {Path(item.output_dir).resolve() for item in self.scan()}
        for data_yaml in root.rglob("data.yaml") if root.is_dir() else []:
            run_dir = data_yaml.parent.resolve()
            if run_dir in known_dirs or not (run_dir / "reports" / "summary.json").is_file():
                continue
            self.create_success(
                "dataset", f"{run_dir.name} · 数据集 · {datetime.fromtimestamp(data_yaml.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}",
                run_dir, data_yaml=str(data_yaml.resolve()), primary_artifact=str(data_yaml.resolve()),
            )
            known_dirs.add(run_dir)
        for params_path in root.rglob("training_params.json") if root.is_dir() else []:
            run_dir = params_path.parent.resolve()
            if run_dir in known_dirs or (run_dir / "FAILED").exists():
                continue
            try:
                params = json.loads(params_path.read_text(encoding="utf-8")); request = params.get("request", {})
            except (OSError, ValueError):
                continue
            self.create_success(
                "training", f"{run_dir.name} · 训练 · {datetime.fromtimestamp(params_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}",
                run_dir, data_yaml=str(request.get("data_yaml", "")), train_model=str(request.get("train_model", "")),
                best_pt=str(params.get("best_pt", "")), yolo_type=str(request.get("yolo_type", "")),
                primary_artifact=str(params.get("best_pt", "")), parameters=request,
            )
            known_dirs.add(run_dir)
        for params_path in root.rglob("conversion_params.json") if root.is_dir() else []:
            run_dir = params_path.parent.resolve()
            if run_dir in known_dirs or (run_dir / "FAILED").exists():
                continue
            try:
                params = json.loads(params_path.read_text(encoding="utf-8")); request = params.get("request", params)
            except (OSError, ValueError):
                continue
            artifacts = params.get("artifacts", [])
            self.create_success(
                "conversion", f"{run_dir.name} · 转换 · {datetime.fromtimestamp(params_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}",
                run_dir, device=str(request.get("device", "")), yolo_type=str(request.get("yolo_type", "")),
                train_model=str(request.get("model_path", request.get("input_model", ""))),
                primary_artifact=str(artifacts[0] if artifacts else ""), parameters=request,
            )
            known_dirs.add(run_dir)
        return self.scan()

    def rename(self, record_id: str, display_name: str) -> HistoryRecord:
        for record in self.scan():
            if record.record_id == record_id:
                record.display_name = display_name.strip() or record.display_name
                return self.register(record)
        raise KeyError(record_id)

    def hide(self, record_id: str) -> None:
        self.hidden_ids.add(record_id)
        self._save_index()
