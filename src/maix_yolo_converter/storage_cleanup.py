from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from .storage import ProjectStorageLayout, storage_usage_summary


CleanupAction = Literal["clear_roots", "clear_docker", "consolidate_grounding", "delete_obsolete"]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _format_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "-" for char in value)


@dataclass(frozen=True)
class CleanupItem:
    item_id: str
    title: str
    description: str
    action: CleanupAction
    paths: tuple[str, ...]
    file_count: int
    reclaimable_bytes: int
    default_selected: bool = True


@dataclass(frozen=True)
class CleanupPlan:
    plan_id: str
    created_at: str
    items: tuple[CleanupItem, ...]

    @property
    def reclaimable_bytes(self) -> int:
        return sum(item.reclaimable_bytes for item in self.items if item.default_selected)


@dataclass(frozen=True)
class CleanupProgress:
    processed_items: int
    total_items: int
    current_item: str
    current_path: str
    released_bytes: int


@dataclass(frozen=True)
class CleanupFailure:
    item_id: str
    message: str


@dataclass(frozen=True)
class CleanupResult:
    plan_id: str
    started_at: str
    completed_at: str
    selected_items: tuple[str, ...]
    completed_items: tuple[str, ...]
    skipped_items: tuple[str, ...]
    failures: tuple[CleanupFailure, ...]
    released_bytes: int
    report_path: str
    cancelled: bool = False


class CleanupCancelled(RuntimeError):
    pass


class CleanupToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def checkpoint(self) -> None:
        if self._cancelled:
            raise CleanupCancelled("缓存清理已取消；已提交的原子清理项保持有效")


class StorageCleanupService:
    GROUNDING_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
    GROUNDING_HUB_NAME = "models--IDEA-Research--grounding-dino-tiny"
    OBSOLETE_DATASET_NAME = "dataset_20260713_184431"

    def __init__(
        self,
        layout: ProjectStorageLayout,
        model_validator: Callable[[Path], None] | None = None,
    ) -> None:
        self.layout = layout
        self.project_root = layout.project_root.resolve()
        self.model_validator = model_validator or self._validate_grounding_snapshot
        self.cleanup_history = layout.history / "storage_cleanup"
        self.lock_path = layout.root / ".cleanup_in_progress"

    @staticmethod
    def _path_size(paths: Iterable[Path]) -> tuple[int, int]:
        count = 0
        size = 0
        for root in paths:
            if not root.exists() or root.is_symlink():
                continue
            if root.is_file():
                try:
                    count += 1
                    size += root.stat().st_size
                except OSError:
                    pass
                continue
            summary = storage_usage_summary(root)
            count += summary.file_count
            size += summary.unique_bytes
        return count, size

    def _cache_roots(self) -> tuple[Path, ...]:
        cache = self.layout.cache
        return (
            self.layout.temp,
            cache / "python",
            cache / "pip",
            cache / "matplotlib",
            cache / "cuda",
            cache / "numba",
            cache / "triton",
            cache / "torchinductor",
            cache / "xdg",
            cache / "huggingface" / "datasets",
            cache / "huggingface" / "transformers",
        )

    def _docker_roots(self) -> tuple[Path, ...]:
        docker = self.project_root / "docker_workspace"
        return (
            docker / "tpu_mlir" / "maix_yolo_converter",
            docker / "pulsar2" / "maix_yolo_converter",
        )

    def _partial_files(self, token: CleanupToken | None = None) -> list[Path]:
        suffixes = (".partial", ".part", ".migration-part")
        result: list[Path] = []
        for root in (self.layout.annotation_models, self.layout.yolo_models, self.layout.cache):
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if token is not None:
                    token.checkpoint()
                try:
                    if path.is_file() and not path.is_symlink() and path.name.endswith(suffixes):
                        result.append(path)
                except OSError:
                    continue
        return result

    def _grounding_paths(self) -> tuple[Path, Path]:
        hub = self.layout.annotation_models / self.GROUNDING_HUB_NAME
        safe_name = _format_id(self.GROUNDING_MODEL_ID.replace("/", "--"))
        return hub, self.layout.annotation_models / "safe_snapshots" / safe_name

    @staticmethod
    def _snapshot_dir(hub: Path) -> Path | None:
        snapshots = hub / "snapshots"
        if not snapshots.is_dir():
            return None
        candidates = [path for path in snapshots.iterdir() if path.is_dir() and (path / "model.safetensors").is_file()]
        return sorted(candidates)[-1] if candidates else None

    @staticmethod
    def _duplicate_reclaimable(hub: Path, snapshot: Path | None, token: CleanupToken | None = None) -> int:
        if snapshot is None:
            return 0
        blobs = hub / "blobs"
        if not blobs.is_dir():
            return 0
        by_size: dict[int, list[Path]] = {}
        for blob in blobs.iterdir():
            if blob.is_file() and not blob.is_symlink():
                by_size.setdefault(blob.stat().st_size, []).append(blob)
        reclaimable = 0
        for source in snapshot.rglob("*"):
            if token is not None:
                token.checkpoint()
            if not source.is_file() or source.is_symlink():
                continue
            matches = by_size.get(source.stat().st_size, [])
            if matches and any(_sha256(source) == _sha256(candidate) for candidate in matches):
                reclaimable += source.stat().st_size
        return reclaimable

    def scan(self, include_obsolete: bool = False, token: CleanupToken | None = None) -> CleanupPlan:
        token = token or CleanupToken()
        token.checkpoint()
        items: list[CleanupItem] = []
        roots = [path for path in self._cache_roots() if path.exists()]
        partials = self._partial_files(token)
        count, size = self._path_size([*roots, *partials])
        if count:
            items.append(CleanupItem(
                "general_cache", "普通缓存与临时文件",
                "Python、下载、编译与推理缓存；不包含 Ultralytics 设置、字体或模型权重。",
                "clear_roots", tuple(str(path) for path in [*roots, *partials]), count, size,
            ))
        token.checkpoint()
        docker_roots = [path for path in self._docker_roots() if path.exists()]
        count, size = self._path_size(docker_roots)
        if count:
            items.append(CleanupItem(
                "docker_staging", "Docker 转换暂存",
                "已同步回本地的校准图片和中间文件；以后转换时会重新生成。",
                "clear_docker", tuple(str(path) for path in docker_roots), count, size,
            ))
        token.checkpoint()
        hub, safe = self._grounding_paths()
        snapshot = self._snapshot_dir(hub)
        reclaimable = self._duplicate_reclaimable(hub, snapshot, token) if hub.is_dir() else 0
        if hub.is_dir() and snapshot is not None:
            count, _size = self._path_size([hub])
            items.append(CleanupItem(
                "grounding_dedup", "Grounding DINO 重复缓存优化",
                "建立并验证单份 safetensors 安全快照，再移除重复 Hugging Face Hub 目录。",
                "consolidate_grounding", (str(hub), str(safe)), count, reclaimable,
            ))
        if include_obsolete:
            obsolete = self.project_root / "outputs" / "datasets" / self.OBSOLETE_DATASET_NAME
            if obsolete.is_dir() and not self._dataset_referenced(obsolete):
                count, size = self._path_size([obsolete])
                items.append(CleanupItem(
                    "obsolete_dataset", "已被替代的旧 v2 数据集",
                    "无历史记录和训练引用，仅用于本次已确认的受控清理。",
                    "delete_obsolete", (str(obsolete),), count, size,
                ))
        return CleanupPlan(uuid4().hex, _now(), tuple(items))

    def _dataset_referenced(self, dataset: Path) -> bool:
        needle = str(dataset.resolve()).casefold()
        roots = (self.layout.history, self.layout.yolo_models)
        for root in roots:
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in {".json", ".yaml", ".yml"}:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    normalized = text.replace("\\\\", "\\").replace("/", os.sep).casefold()
                    if needle in normalized:
                        return True
                except OSError:
                    continue
        manifest_roots = tuple(dict.fromkeys((
            (self.project_root / "outputs").resolve(), self.layout.outputs.resolve(),
        )))
        for root in manifest_roots:
            if not root.is_dir():
                continue
            for path in root.rglob("dataset_manifest.json"):
                try:
                    # A dataset's own manifest is not an external dependency.
                    if path.resolve() == dataset.resolve() / "dataset_manifest.json":
                        continue
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    normalized = text.replace("\\\\", "\\").replace("/", os.sep).casefold()
                    if needle in normalized:
                        return True
                except OSError:
                    continue
        return False

    def _assert_exact_root(self, path: Path, allowed: Iterable[Path]) -> Path:
        if path.is_symlink():
            raise RuntimeError(f"拒绝清理符号链接目录：{path}")
        resolved = path.resolve()
        expected = {item.resolve() for item in allowed}
        if resolved not in expected:
            raise RuntimeError(f"拒绝清理非白名单路径：{resolved}")
        try:
            resolved.relative_to(self.project_root)
        except ValueError as exc:
            raise RuntimeError(f"拒绝清理项目外路径：{resolved}") from exc
        return resolved

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            shutil.rmtree(path)

    def _clear_roots(self, item: CleanupItem, token: CleanupToken) -> None:
        allowed_roots = self._cache_roots()
        allowed_partials = set(self._partial_files(token))
        for raw in item.paths:
            token.checkpoint()
            path = Path(raw)
            if path in allowed_partials:
                self._remove_path(path)
                continue
            root = self._assert_exact_root(path, allowed_roots)
            if root.is_dir():
                for child in list(root.iterdir()):
                    if child == self.lock_path:
                        continue
                    self._remove_path(child)

    def _clear_docker(self, item: CleanupItem, token: CleanupToken) -> None:
        allowed = self._docker_roots()
        for raw in item.paths:
            token.checkpoint()
            root = self._assert_exact_root(Path(raw), allowed)
            for child in list(root.iterdir()) if root.is_dir() else []:
                self._remove_path(child)

    @staticmethod
    def _validate_grounding_snapshot(snapshot: Path) -> None:
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("无法验证 Grounding DINO：缺少 transformers") from exc
        processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(snapshot), local_files_only=True, use_safetensors=True,
        )
        if processor is None or model is None:
            raise RuntimeError("Grounding DINO 安全快照验证失败")
        del processor, model
        gc.collect()

    def _consolidate_grounding(self, item: CleanupItem, token: CleanupToken) -> None:
        hub, safe = self._grounding_paths()
        if tuple(Path(value).resolve() for value in item.paths) != (hub.resolve(), safe.resolve()):
            raise RuntimeError("Grounding DINO 清理计划路径不匹配")
        snapshot = self._snapshot_dir(hub)
        if snapshot is None:
            return
        token.checkpoint()
        staging = safe.with_name(safe.name + f".cleanup-{uuid4().hex}")
        created_safe = False
        try:
            if safe.is_dir():
                self.model_validator(safe)
            else:
                for source in snapshot.rglob("*"):
                    if not source.is_file() or source.is_symlink():
                        continue
                    relative = source.relative_to(snapshot)
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(source, target)
                    except OSError:
                        shutil.copy2(source, target)
                    if target.stat().st_size != source.stat().st_size or _sha256(target) != _sha256(source):
                        raise RuntimeError(f"Grounding DINO 安全快照校验失败：{relative}")
                required = (staging / "config.json", staging / "preprocessor_config.json", staging / "model.safetensors")
                if not all(path.is_file() for path in required):
                    raise RuntimeError("Grounding DINO 安全快照缺少必要文件")
                self.model_validator(staging)
                safe.parent.mkdir(parents=True, exist_ok=True)
                staging.replace(safe)
                created_safe = True
            token.checkpoint()
            shutil.rmtree(hub)
            self._reconcile_migration_manifest(hub, safe)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            if created_safe and hub.exists():
                shutil.rmtree(safe, ignore_errors=True)
            raise

    def _reconcile_migration_manifest(self, removed_root: Path, safe: Path) -> None:
        manifest_path = self.layout.migration / "migration_manifest.json"
        if not manifest_path.is_file():
            return
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        before = list(data.get("final_files", []))
        retained = []
        for item in before:
            path = Path(str(item.get("path", ""))).resolve()
            try:
                path.relative_to(removed_root.resolve())
            except ValueError:
                retained.append(item)
        safe_files = [
            {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": _sha256(path)}
            for path in safe.rglob("*") if path.is_file() and not path.is_symlink()
        ]
        data["final_files"] = retained + safe_files
        events = list(data.get("cleanup_events", []))
        events.append({
            "completed_at": _now(), "action": "consolidate_grounding_safe_snapshot",
            "removed_root": str(removed_root), "safe_snapshot": str(safe),
            "removed_manifest_entries": len(before) - len(retained), "safe_files": len(safe_files),
        })
        data["cleanup_events"] = events
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, manifest_path)

    def _delete_obsolete(self, item: CleanupItem, token: CleanupToken) -> None:
        token.checkpoint()
        expected = self.project_root / "outputs" / "datasets" / self.OBSOLETE_DATASET_NAME
        target = self._assert_exact_root(Path(item.paths[0]), (expected,))
        if self._dataset_referenced(target):
            raise RuntimeError(f"旧数据集已被历史或训练记录引用，已跳过：{target}")
        shutil.rmtree(target)

    def _acquire_lock(self, plan_id: str) -> None:
        self.layout.root.mkdir(parents=True, exist_ok=True)
        if self.lock_path.is_file():
            try:
                lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
                pid = int(lock.get("pid", 0))
                os.kill(pid, 0)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                self.lock_path.unlink(missing_ok=True)
        try:
            descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError("已有存储清理任务正在运行") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"plan_id": plan_id, "pid": os.getpid(), "started_at": _now()}, stream, ensure_ascii=False)

    def execute(
        self,
        plan: CleanupPlan,
        selected_items: Iterable[str],
        progress: Callable[[CleanupProgress], None] | None = None,
        token: CleanupToken | None = None,
    ) -> CleanupResult:
        progress = progress or (lambda _value: None)
        token = token or CleanupToken()
        selected = tuple(dict.fromkeys(selected_items))
        chosen = [item for item in plan.items if item.item_id in selected]
        started = _now()
        completed: list[str] = []
        skipped = [item.item_id for item in plan.items if item.item_id not in selected]
        failures: list[CleanupFailure] = []
        cancelled = False
        self._acquire_lock(plan.plan_id)
        free_before = shutil.disk_usage(self.project_root).free
        try:
            for index, item in enumerate(chosen, start=1):
                try:
                    token.checkpoint()
                    progress(CleanupProgress(index - 1, len(chosen), item.title, item.paths[0] if item.paths else "", max(0, shutil.disk_usage(self.project_root).free - free_before)))
                    if item.action == "clear_roots":
                        self._clear_roots(item, token)
                    elif item.action == "clear_docker":
                        self._clear_docker(item, token)
                    elif item.action == "consolidate_grounding":
                        self._consolidate_grounding(item, token)
                    elif item.action == "delete_obsolete":
                        self._delete_obsolete(item, token)
                    completed.append(item.item_id)
                except CleanupCancelled:
                    cancelled = True
                    break
                except Exception as exc:
                    failures.append(CleanupFailure(item.item_id, str(exc)))
            released = max(0, shutil.disk_usage(self.project_root).free - free_before)
            report_path = self._write_report(plan, selected, completed, skipped, failures, released, cancelled, started)
            progress(CleanupProgress(len(completed), len(chosen), "清理完成" if not cancelled else "已取消", str(report_path), released))
            return CleanupResult(
                plan.plan_id, started, _now(), selected, tuple(completed), tuple(skipped), tuple(failures),
                released, str(report_path), cancelled,
            )
        finally:
            self.lock_path.unlink(missing_ok=True)

    def _write_report(
        self, plan: CleanupPlan, selected: tuple[str, ...], completed: list[str], skipped: list[str],
        failures: list[CleanupFailure], released: int, cancelled: bool, started: str,
    ) -> Path:
        self.cleanup_history.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.cleanup_history / f"cleanup_{stamp}_{plan.plan_id[:8]}.json"
        payload = {
            "schema_version": 1, "plan": asdict(plan), "started_at": started, "completed_at": _now(),
            "selected_items": list(selected), "completed_items": completed, "skipped_items": skipped,
            "failures": [asdict(item) for item in failures], "released_bytes": released, "cancelled": cancelled,
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
        return path
