from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable


DATA_ROOT_NAME = "maix_yolo_data"
MIGRATION_MARKER = ".migration_incomplete"


@dataclass(frozen=True)
class ProjectStorageLayout:
    project_root: Path
    root: Path
    annotation_models: Path
    yolo_models: Path
    workspaces: Path
    outputs: Path
    history: Path
    history_index: Path
    cache: Path
    temp: Path
    migration: Path
    config: Path
    settings_file: Path
    bootstrap_file: Path
    envs: Path
    converter_env: Path
    docker_workspace: Path
    downloads: Path

    @classmethod
    def from_project(cls, project_root: str | Path, data_root: str | Path | None = None) -> "ProjectStorageLayout":
        project = Path(project_root).resolve()
        override = os.environ.get("MAIX_YOLO_DATA_ROOT", "").strip()
        value = Path(override or data_root or DATA_ROOT_NAME).expanduser()
        root = (value if value.is_absolute() else project / value).resolve()
        return cls(
            project_root=project,
            root=root,
            annotation_models=root / "models" / "annotation",
            yolo_models=root / "models" / "yolo",
            workspaces=root / "workspaces",
            outputs=root / "outputs",
            history=root / "history",
            history_index=root / "history" / "history_index.json",
            cache=root / "cache",
            temp=root / "temp",
            migration=root / "migration",
            config=root / "config",
            settings_file=root / "config" / "settings.yaml",
            bootstrap_file=root / "config" / "bootstrap.json",
            envs=root / "envs",
            converter_env=root / "envs" / "converter",
            docker_workspace=root / "docker_workspace",
            downloads=root / "downloads",
        )

    @classmethod
    def current(cls) -> "ProjectStorageLayout":
        project = Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or Path.cwd())
        return cls.from_project(project)

    def ensure(self) -> "ProjectStorageLayout":
        for path in (
            self.root, self.annotation_models, self.yolo_models, self.workspaces,
            self.outputs, self.history, self.cache, self.temp, self.migration,
            self.config, self.envs, self.docker_workspace, self.downloads,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class StorageUsageSummary:
    file_count: int
    logical_bytes: int
    unique_bytes: int


class StoragePolicyError(ValueError):
    pass


class StoragePolicy:
    def __init__(self, project_root: str | Path | Iterable[str | Path]) -> None:
        values = (project_root,) if isinstance(project_root, (str, Path)) else tuple(project_root)
        if not values:
            raise ValueError("写入白名单不能为空")
        self.roots = tuple(Path(value).resolve() for value in values)
        self.project_root = self.roots[0]

    def assert_write_path(self, path: str | Path, purpose: str = "输出") -> Path:
        candidate = Path(path).expanduser()
        resolved = (candidate if candidate.is_absolute() else self.project_root / candidate).resolve()
        if not any(_is_relative_to(resolved, root) for root in self.roots):
            allowed = "；".join(str(root) for root in self.roots)
            raise StoragePolicyError(f"{purpose}必须位于项目目录内：{allowed}\n当前路径：{resolved}")
        return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def runtime_environment(layout: ProjectStorageLayout) -> dict[str, str]:
    cache = layout.cache
    return {
        "MAIX_YOLO_PROJECT_ROOT": str(layout.project_root),
        "MAIX_YOLO_DATA_ROOT": str(layout.root),
        "TEMP": str(layout.temp),
        "TMP": str(layout.temp),
        "TMPDIR": str(layout.temp),
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "TRANSFORMERS_CACHE": str(cache / "huggingface" / "transformers"),
        "HF_DATASETS_CACHE": str(cache / "huggingface" / "datasets"),
        "TORCH_HOME": str(cache / "torch"),
        # Ultralytics appends its own "Ultralytics" directory to this base.
        "YOLO_CONFIG_DIR": str(cache),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
    }


def configure_runtime_environment(layout: ProjectStorageLayout) -> ProjectStorageLayout:
    layout.ensure()
    for key, value in runtime_environment(layout).items():
        os.environ[key] = value
        Path(value).mkdir(parents=True, exist_ok=True) if key.endswith(("CACHE_DIR", "_HOME")) else None
    _configure_ultralytics_settings(layout)
    tempfile.tempdir = str(layout.temp)
    return layout


def storage_usage_summary(root: str | Path) -> StorageUsageSummary:
    """Count files and avoid charging NTFS hard links more than once."""
    pending = [Path(root)]
    file_count = 0
    logical_bytes = 0
    unique_bytes = 0
    seen_files: set[tuple[int, int]] = set()
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            stat = entry.stat(follow_symlinks=False)
                            file_count += 1
                            logical_bytes += stat.st_size
                            identity = _file_identity(Path(entry.path), stat)
                            if identity not in seen_files:
                                unique_bytes += stat.st_size
                                seen_files.add(identity)
                    except OSError:
                        continue
        except OSError:
            continue
    return StorageUsageSummary(file_count, logical_bytes, unique_bytes)


def _file_identity(path: Path, stat: os.stat_result) -> tuple[int, int]:
    # Modern Python exposes the stable Windows file index as st_ino. Prefer it
    # over opening every file through Win32 just to retrieve the same identity.
    if stat.st_ino:
        return stat.st_dev, stat.st_ino
    if os.name != "nt":
        return stat.st_dev, hash(path.resolve())
    try:
        import ctypes
        from ctypes import wintypes

        class ByHandleFileInformation(ctypes.Structure):
            _fields_ = [
                ("file_attributes", wintypes.DWORD), ("creation_time", wintypes.FILETIME),
                ("last_access_time", wintypes.FILETIME), ("last_write_time", wintypes.FILETIME),
                ("volume_serial_number", wintypes.DWORD), ("file_size_high", wintypes.DWORD),
                ("file_size_low", wintypes.DWORD), ("number_of_links", wintypes.DWORD),
                ("file_index_high", wintypes.DWORD), ("file_index_low", wintypes.DWORD),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        create_file.restype = wintypes.HANDLE
        handle = create_file(str(path), 0x80, 0x1 | 0x2 | 0x4, None, 3, 0, None)
        if handle == wintypes.HANDLE(-1).value:
            raise OSError(ctypes.get_last_error())
        try:
            information = ByHandleFileInformation()
            if not kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
                raise OSError(ctypes.get_last_error())
            index = (information.file_index_high << 32) | information.file_index_low
            return information.volume_serial_number, index
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, ValueError):
        return stat.st_dev, stat.st_ino or hash(path.resolve())


def storage_usage(root: str | Path) -> tuple[int, int]:
    summary = storage_usage_summary(root)
    return summary.file_count, summary.logical_bytes


def _configure_ultralytics_settings(layout: ProjectStorageLayout) -> int:
    """Keep Ultralytics' own derived write paths inside the managed data root."""
    settings_dir = layout.cache / "ultralytics"
    settings_dir.mkdir(parents=True, exist_ok=True)
    settings_path = settings_dir / "settings.json"
    settings: dict[str, object] = {}
    changed = 0
    original_json = ""
    if settings_path.is_file():
        try:
            original_json = settings_path.read_text(encoding="utf-8")
            loaded = json.loads(original_json)
            if isinstance(loaded, dict):
                settings = loaded
        except (OSError, json.JSONDecodeError):
            settings = {}
    settings.update({
        "datasets_dir": str(layout.outputs / "datasets"),
        "weights_dir": str(layout.yolo_models),
        "runs_dir": str(layout.workspaces),
    })
    updated_json = json.dumps(settings, ensure_ascii=False, indent=2)
    if updated_json != original_json:
        temporary = settings_path.with_suffix(".json.tmp")
        temporary.write_text(updated_json, encoding="utf-8")
        os.replace(temporary, settings_path)
        changed += 1

    yaml_path = settings_dir / "settings.yaml"
    if yaml_path.is_file():
        original_yaml = yaml_path.read_text(encoding="utf-8")
        replacements = {
            "datasets_dir": str(layout.outputs / "datasets"),
            "weights_dir": str(layout.yolo_models),
            "runs_dir": str(layout.workspaces),
        }
        lines = original_yaml.splitlines()
        found: set[str] = set()
        for index, line in enumerate(lines):
            key = line.partition(":")[0].strip()
            if key in replacements:
                lines[index] = f"{key}: {replacements[key]}"
                found.add(key)
        lines.extend(f"{key}: {value}" for key, value in replacements.items() if key not in found)
        updated_yaml = "\n".join(lines) + "\n"
        if updated_yaml != original_yaml:
            temporary = yaml_path.with_suffix(".yaml.tmp")
            temporary.write_text(updated_yaml, encoding="utf-8")
            os.replace(temporary, yaml_path)
            changed += 1
    return changed


@dataclass(frozen=True)
class MigrationFile:
    source: Path
    target: Path
    size: int
    sha256: str


@dataclass
class MigrationPlan:
    source_root: Path
    source_ultralytics: Path | None
    files: list[MigrationFile]
    skipped_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return sum(item.size for item in self.files)


@dataclass(frozen=True)
class MigrationProgress:
    processed_files: int
    total_files: int
    processed_bytes: int
    total_bytes: int
    current_file: str


@dataclass
class MigrationResult:
    copied_files: int
    copied_bytes: int
    skipped_bytes: int
    rewritten_files: int
    manifest_path: Path
    deleted_sources: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class StorageMigrationService:
    def __init__(
        self,
        layout: ProjectStorageLayout,
        source_root: str | Path,
        source_ultralytics: str | Path | None = None,
    ) -> None:
        self.layout = layout
        self.source_root = Path(source_root).resolve()
        self.source_ultralytics = Path(source_ultralytics).resolve() if source_ultralytics else None

    @staticmethod
    def _tree_files(source: Path, target: Path) -> list[tuple[Path, Path]]:
        if not source.is_dir():
            return []
        return [(path, target / path.relative_to(source)) for path in source.rglob("*") if path.is_file()]

    def _selected_pairs(self) -> list[tuple[Path, Path]]:
        models = self.source_root / "models"
        pairs: list[tuple[Path, Path]] = []
        pairs += self._tree_files(models / "safe_snapshots", self.layout.annotation_models / "safe_snapshots")
        pairs += self._tree_files(
            models / "models--IDEA-Research--grounding-dino-tiny",
            self.layout.annotation_models / "models--IDEA-Research--grounding-dino-tiny",
        )
        pairs += self._tree_files(
            models / "translation" / "zh_en_1_9",
            self.layout.annotation_models / "translation" / "zh_en_1_9",
        )
        pairs += self._tree_files(models / "yolo", self.layout.yolo_models)
        if self.source_ultralytics and self.source_ultralytics.is_dir():
            pairs += self._tree_files(self.source_ultralytics, self.layout.cache / "ultralytics")
        return pairs

    def build_plan(self, progress: Callable[[MigrationProgress], None] | None = None) -> MigrationPlan:
        progress = progress or (lambda _value: None)
        pairs = self._selected_pairs()
        selected_sources = {source.resolve() for source, _target in pairs}
        all_files = [path for path in self.source_root.rglob("*") if path.is_file()]
        if self.source_ultralytics and self.source_ultralytics.is_dir():
            all_files.extend(path for path in self.source_ultralytics.rglob("*") if path.is_file())
        total = sum(source.stat().st_size for source, _target in pairs)
        processed = 0
        files: list[MigrationFile] = []
        for index, (source, target) in enumerate(pairs, start=1):
            size = source.stat().st_size
            files.append(MigrationFile(source, target, size, _sha256(source)))
            processed += size
            progress(MigrationProgress(index, len(pairs), processed, total, str(source)))
        skipped = sum(path.stat().st_size for path in all_files if path.resolve() not in selected_sources)
        return MigrationPlan(self.source_root, self.source_ultralytics, files, skipped)

    @staticmethod
    def _replace_paths(text: str, replacements: list[tuple[Path, Path]]) -> str:
        result = text
        for old, new in replacements:
            old_text, new_text = str(old), str(new)
            result = result.replace(old_text, new_text)
            result = result.replace(old_text.replace("\\", "\\\\"), new_text.replace("\\", "\\\\"))
            result = result.replace(old_text.replace("\\", "/"), new_text.replace("\\", "/"))
        return result

    def _rewrite_metadata(self) -> int:
        replacements = [
            (self.source_root / "models" / "yolo", self.layout.yolo_models),
            (self.source_root / "models", self.layout.annotation_models),
            (self.source_root, self.layout.root),
        ]
        count = 0
        suffixes = {".json", ".yaml", ".yml"}
        for root in (self.layout.yolo_models, self.layout.annotation_models):
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in suffixes:
                    continue
                try:
                    original = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                updated = self._replace_paths(original, replacements)
                if updated != original:
                    path.write_text(updated, encoding="utf-8")
                    count += 1
        return count

    def execute(
        self,
        plan: MigrationPlan,
        progress: Callable[[MigrationProgress], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> MigrationResult:
        progress = progress or (lambda _value: None)
        cancelled = cancelled or (lambda: False)
        self.layout.ensure()
        marker = self.layout.migration / MIGRATION_MARKER
        marker.write_text(json.dumps({"source": str(self.source_root)}, ensure_ascii=False), encoding="utf-8")
        processed = 0
        for index, item in enumerate(plan.files, start=1):
            if cancelled():
                raise RuntimeError("存储迁移已取消；C 盘源目录未删除")
            item.target.parent.mkdir(parents=True, exist_ok=True)
            if not item.target.is_file() or item.target.stat().st_size != item.size or _sha256(item.target) != item.sha256:
                temporary = item.target.with_name(item.target.name + ".migration-part")
                shutil.copy2(item.source, temporary)
                if temporary.stat().st_size != item.size or _sha256(temporary) != item.sha256:
                    temporary.unlink(missing_ok=True)
                    raise RuntimeError(f"迁移文件校验失败：{item.source}")
                os.replace(temporary, item.target)
            processed += item.size
            progress(MigrationProgress(index, len(plan.files), processed, plan.total_bytes, str(item.source)))
        self.verify(plan)
        rewritten = self._rewrite_metadata()
        rewritten += _configure_ultralytics_settings(self.layout)
        final_files = [
            {"path": str(item.target), "size": item.target.stat().st_size, "sha256": _sha256(item.target)}
            for item in plan.files
        ]
        manifest_path = self.layout.migration / "migration_manifest.json"
        manifest_path.write_text(json.dumps({
            "schema_version": 1,
            "source_root": str(self.source_root),
            "target_root": str(self.layout.root),
            "files": [{**asdict(item), "source": str(item.source), "target": str(item.target)} for item in plan.files],
            "total_bytes": plan.total_bytes,
            "skipped_bytes": plan.skipped_bytes,
            "rewritten_files": rewritten,
            "final_files": final_files,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        marker.unlink(missing_ok=True)
        return MigrationResult(len(plan.files), plan.total_bytes, plan.skipped_bytes, rewritten, manifest_path)

    def verify(self, plan: MigrationPlan) -> None:
        for item in plan.files:
            if not item.target.is_file() or item.target.stat().st_size != item.size or _sha256(item.target) != item.sha256:
                raise RuntimeError(f"迁移结果校验失败：{item.target}")

    def delete_verified_sources(self, plan: MigrationPlan, result: MigrationResult) -> MigrationResult:
        self.verify_final_manifest(result.manifest_path)
        result.deleted_sources.extend(self._delete_source_roots())
        return result

    def verify_final_manifest(self, manifest_path: str | Path) -> dict[str, object]:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if Path(str(manifest.get("source_root", ""))).resolve() != self.source_root:
            raise RuntimeError("迁移清单的源目录与当前清理目标不一致")
        if Path(str(manifest.get("target_root", ""))).resolve() != self.layout.root:
            raise RuntimeError("迁移清单的数据根与当前项目配置不一致")
        for item in manifest.get("final_files", []):
            path = Path(item["path"]).resolve()
            try:
                path.relative_to(self.layout.root)
            except ValueError as exc:
                raise RuntimeError(f"迁移清单包含项目外路径：{path}") from exc
            if not path.is_file() or path.stat().st_size != item["size"] or _sha256(path) != item["sha256"]:
                raise RuntimeError(f"迁移最终清单校验失败：{path}")
        return manifest

    def _delete_source_roots(self) -> list[str]:
        deleted: list[str] = []
        expected = Path(os.environ.get("LOCALAPPDATA", "")) / "MaixYoloConverter"
        if self.source_root != expected.resolve() or self.source_root.name != "MaixYoloConverter":
            raise RuntimeError(f"拒绝删除非预期源目录：{self.source_root}")
        if self.source_root.is_dir():
            shutil.rmtree(self.source_root)
            deleted.append(str(self.source_root))
        if self.source_ultralytics and self.source_ultralytics.is_dir():
            expected_ultralytics = Path(os.environ.get("APPDATA", "")) / "Ultralytics"
            if self.source_ultralytics != expected_ultralytics.resolve():
                raise RuntimeError(f"拒绝删除非预期 Ultralytics 目录：{self.source_ultralytics}")
            shutil.rmtree(self.source_ultralytics)
            deleted.append(str(self.source_ultralytics))
        return deleted

    def cleanup_from_manifest(self, manifest_path: str | Path) -> list[str]:
        self.verify_final_manifest(manifest_path)
        return self._delete_source_roots()
