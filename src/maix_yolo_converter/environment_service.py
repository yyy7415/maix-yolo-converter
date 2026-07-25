from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

from .annotation.capabilities import AnnotationCapabilityProbe
from .config import AppSettings
from .environment_models import (
    ENVIRONMENT_SNAPSHOT_SCHEMA, EnvironmentAction, EnvironmentIssue,
    EnvironmentSnapshot, ProbePolicy,
)
from .python_environment import discover_python_candidates, select_best_python_candidate
from .runtime_modules import MODULE_GROUPS, PythonModuleSnapshot, probe_python_modules
from .storage import ProjectStorageLayout
from .toolchain_discovery import ToolchainDiscoveryService


def _run(command: list[str], timeout: float = 12.0) -> tuple[int, str]:
    try:
        process = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return process.returncode, (process.stdout or process.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, str(exc)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _free_bytes(path: str) -> int | None:
    if not path:
        return None
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


def _docker_data_location(runner: Callable[[list[str], float], tuple[int, str]] = _run) -> str:
    candidates = (
        Path(os.environ.get("APPDATA", "")) / "Docker" / "settings-store.json",
        Path(os.environ.get("APPDATA", "")) / "Docker" / "settings.json",
    )
    for path in candidates:
        try:
            is_file = path.is_file()
        except OSError:
            continue
        if not is_file:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("CustomWslDistroDir", "customWslDistroDir", "dataFolder", "diskImageLocation", "wslDiskPath", "WslEngineDataRoot"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
    default_wsl_disk = local_app_data / "Docker" / "wsl"
    try:
        default_wsl_disk_exists = default_wsl_disk.exists()
    except OSError:
        default_wsl_disk_exists = False
    if default_wsl_disk_exists:
        return str(default_wsl_disk)
    code, output = runner(["docker", "info", "--format", "{{.DockerRootDir}}"], 12.0)
    return output if code == 0 else ""


def _fingerprint(settings: AppSettings, candidates: list[dict[str, Any]]) -> str:
    payload = {
        "conversion_python": settings.conversion_python_executable,
        "training_python": settings.python_executable,
        "containers": settings.toolchain_containers,
        "models": {
            "grounding_dino": settings.annotation_grounding_model,
            "sam2": settings.annotation_sam2_model,
            "clip": settings.annotation_clip_model,
        },
        "candidates": candidates,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _candidate_dict(candidate) -> dict[str, Any]:
    return {
        "path": str(candidate.path), "source": candidate.source, "version": candidate.version,
        "architecture_bits": candidate.architecture_bits, "valid": candidate.valid,
        "runtime_ready": candidate.runtime_ready, "detail": candidate.detail,
        "missing_modules": list(candidate.missing_modules), "torch_version": candidate.torch_version,
        "cuda_available": candidate.cuda_available, "cuda_devices": list(candidate.cuda_devices),
    }


def _module_dict(snapshot: PythonModuleSnapshot | None) -> dict[str, Any]:
    if snapshot is None:
        return {"executable": "", "version": "", "groups": {}, "error": "未选择 Python"}
    return {
        "executable": snapshot.executable, "version": snapshot.version,
        "architecture_bits": snapshot.architecture_bits,
        "groups": {
            group: {
                item.requirement.import_name: {
                    "available": item.available, "version": item.version,
                }
                for item in items
            }
            for group, items in snapshot.groups.items()
        },
        "error": snapshot.error,
    }


class EnvironmentProbeService:
    """The single authoritative environment detector used by all UI layers."""

    def __init__(
        self,
        layout: ProjectStorageLayout,
        settings: AppSettings,
        *,
        runner: Callable[[list[str], float], tuple[int, str]] = _run,
        python_discoverer=discover_python_candidates,
        module_probe=probe_python_modules,
        toolchain_factory=ToolchainDiscoveryService,
        annotation_factory=AnnotationCapabilityProbe,
    ) -> None:
        self.layout = layout
        self.settings = settings
        self.runner = runner
        self.python_discoverer = python_discoverer
        self.module_probe = module_probe
        self.toolchain_factory = toolchain_factory
        self.annotation_factory = annotation_factory
        self._docker_installed = False

    @property
    def snapshot_path(self) -> Path:
        configured = str(getattr(self.settings, "environment_snapshot_path", "") or "").strip()
        return Path(configured) if configured else self.layout.config / "environment_snapshot.json"

    def probe(self, policy: ProbePolicy | None = None) -> EnvironmentSnapshot:
        policy = policy or ProbePolicy()
        try:
            candidates = self.python_discoverer(
                self.layout,
                self.settings.conversion_python_executable or self.settings.python_executable,
            )
        except Exception:
            # A broken registry/Conda installation must not prevent the rest
            # of the snapshot (Docker, models and disk state) from rendering.
            candidates = []
        candidate_dicts = [_candidate_dict(item) for item in candidates]
        selected = select_best_python_candidate(candidates)
        conversion_path = str(selected.path) if selected else ""
        module_cache: dict[tuple[str, tuple[str, ...]], PythonModuleSnapshot] = {}

        def probe_modules(path: Path | None, groups: tuple[str, ...]) -> PythonModuleSnapshot | None:
            if path is None or not path.is_file():
                return None
            key = (str(path.resolve()), tuple(groups))
            if key in module_cache:
                return module_cache[key]
            try:
                result = self.module_probe(path, groups)
            except Exception as exc:
                return PythonModuleSnapshot(str(path), "", 0, {}, str(exc))
            module_cache[key] = result
            return result

        conversion_modules = probe_modules(selected.path if selected else None, tuple(MODULE_GROUPS))
        configured_training = Path(self.settings.python_executable) if self.settings.python_executable else None
        # When no separate training interpreter is configured, reuse the best
        # CUDA-capable candidate.  This is discovery only; it never installs or
        # changes that environment.
        if configured_training is None:
            cuda_candidate = next((item for item in candidates if item.runtime_ready and item.cuda_available), None)
            configured_training = cuda_candidate.path if cuda_candidate else None
        training_path = configured_training
        training_modules = probe_modules(training_path, ("training", "analysis", "annotation"))

        docker_path, docker_version, docker_running = self._docker_state()
        toolchains: dict[str, dict[str, Any]] = {}
        if docker_running:
            try:
                toolchain_service = self.toolchain_factory(self.layout, self.settings, runner=self.runner)
                activation_results = {}
                if policy.allow_start_adopted_container and hasattr(toolchain_service, "activate_adopted_containers"):
                    activation_results = toolchain_service.activate_adopted_containers() or {}
                preferred = self.settings.preferred_device if self.settings.preferred_device in {"MaixCAM", "MaixCAM2"} else ""
                try:
                    reports = toolchain_service.discover_all((preferred,) if preferred else ())
                except TypeError:
                    # Compatibility with third-party/legacy discovery adapters
                    # that still expose discover_all() without the selection
                    # argument.
                    reports = toolchain_service.discover_all()
                toolchains = {device: asdict(toolchain_service.to_status(report)) for device, report in reports.items()}
                for device, activation in activation_results.items():
                    success, detail = activation
                    if not success:
                        toolchains[device].update({
                            "ready": False,
                            "state": "probe_failed",
                            "detail": f"容器自动启动或配置失败：{detail}",
                        })
            except Exception as exc:
                toolchains = {
                    "MaixCAM": {"device": "MaixCAM", "ready": False, "state": "probe_failed", "detail": str(exc)},
                    "MaixCAM2": {"device": "MaixCAM2", "ready": False, "state": "probe_failed", "detail": str(exc)},
                }
        else:
            toolchains = {
                "MaixCAM": {"device": "MaixCAM", "ready": False, "state": "missing", "detail": "Docker 未就绪"},
                "MaixCAM2": {"device": "MaixCAM2", "ready": False, "state": "missing", "detail": "Docker 未就绪"},
            }
            preferred = self.settings.preferred_device if self.settings.preferred_device in {"MaixCAM", "MaixCAM2"} else ""
            if preferred:
                other = "MaixCAM2" if preferred == "MaixCAM" else "MaixCAM"
                toolchains[other]["state"] = "unselected"
                toolchains[other]["detail"] = ""

        annotation_python = self.settings.python_executable or (str(selected.path) if selected and selected.cuda_available else "")
        try:
            annotation = self.annotation_factory(
                self.layout, annotation_python,
                grounding_model=self.settings.annotation_grounding_model,
                sam2_model=self.settings.annotation_sam2_model,
                clip_model=self.settings.annotation_clip_model,
                cache_dir=Path(self.settings.annotation_cache_dir),
                clip_required=False,
                vision_api_configured=bool(
                    self.settings.vision_api_enabled and self.settings.vision_api_base_url and self.settings.vision_api_model
                ),
            ).probe()
        except Exception:
            annotation = None
        annotation_models = {
            name: {
                "state": item.state, "state_label": item.state_label, "usable": item.usable,
                "detail": item.detail, "path": item.model_path,
            }
            for name, item in (annotation.capabilities.items() if annotation is not None else ())
        }
        stages = self._stages(conversion_modules, training_modules, toolchains, annotation_models)
        issues, actions = self._issues_actions(
            selected, conversion_modules, training_modules, docker_running, docker_path, toolchains, stages,
        )
        snapshot = EnvironmentSnapshot(
            schema_version=ENVIRONMENT_SNAPSHOT_SCHEMA,
            probe_id=uuid.uuid4().hex,
            probed_at=_utc_now(),
            project_root=str(self.layout.project_root),
            data_root=str(self.layout.root),
            selected_python=conversion_path,
            python_candidates=tuple(candidate_dicts),
            roles={
                "gui": {"executable": sys.executable},
                "conversion": {
                    "executable": conversion_path,
                    "modules": _module_dict(conversion_modules),
                    "mode": "adopted" if conversion_path and conversion_path == self.settings.conversion_python_executable else "project_venv",
                },
                "training": {"executable": str(training_path or ""), "modules": _module_dict(training_modules)},
                "annotation": {"executable": annotation_python, "cuda_available": bool(annotation and annotation.cuda_available)},
            },
            docker={
                "installed": self._docker_installed, "running": docker_running,
                "version": docker_version, "data_path": docker_path, "free_bytes": _free_bytes(docker_path),
                "wsl2": self._wsl_ready(),
            },
            toolchains=toolchains,
            annotation_models=annotation_models,
            stages=stages,
            issues=tuple(issues),
            actions=tuple(actions),
            input_fingerprint=_fingerprint(self.settings, candidate_dicts),
            legacy_annotation=annotation,
            legacy_conversion_modules=conversion_modules,
            legacy_training_modules=training_modules,
        )
        snapshot = replace(snapshot, system={
            "platform": platform.platform(), "system_drive": os.environ.get("SystemDrive", "C:"),
            "gpu": list(annotation.cuda_devices) if annotation is not None else [],
        })
        previous = self.load_last()
        if previous is not None and previous.deep_probe:
            deep_status = previous.deep_probe_status
            if previous.input_fingerprint != snapshot.input_fingerprint:
                deep_status = "stale"
            snapshot = replace(
                snapshot,
                deep_probe=previous.deep_probe,
                deep_probe_status=deep_status,
                privilege=previous.privilege,
                docker_diagnostics=previous.docker_diagnostics,
                windows_capabilities=previous.windows_capabilities,
                gpu_diagnostics=previous.gpu_diagnostics,
            )
        self.settings.environment_last_probe_at = snapshot.probed_at
        self.settings.environment_state = {
            "probe_id": snapshot.probe_id, "stages": dict(snapshot.stages),
            "ready": snapshot.ready, "fingerprint": snapshot.input_fingerprint,
        }
        self.settings.environment_actions = [asdict(item) for item in snapshot.actions]
        if policy.persist_snapshot:
            self._persist(snapshot)
        return snapshot

    def load_last(self, current_fingerprint: str = "") -> EnvironmentSnapshot | None:
        try:
            data = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            snapshot = EnvironmentSnapshot.from_dict(data)
            if snapshot.schema_version != ENVIRONMENT_SNAPSHOT_SCHEMA:
                return None
            return replace(snapshot, stale=bool(current_fingerprint and snapshot.input_fingerprint != current_fingerprint))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def _persist(self, snapshot: EnvironmentSnapshot) -> None:
        self.layout.config.mkdir(parents=True, exist_ok=True)
        temporary = self.snapshot_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(snapshot.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.snapshot_path)

    def _docker_state(self) -> tuple[str, str, bool]:
        code, version = self.runner(["docker", "version", "--format", "{{.Server.Version}}"], 12.0)
        installed = bool(shutil.which("docker")) or code != -1
        self._docker_installed = installed
        return (_docker_data_location(self.runner) if code == 0 else "", version if code == 0 else "", installed and code == 0)

    def _wsl_ready(self) -> bool:
        if os.name != "nt":
            return False
        code, output = self.runner(["wsl.exe", "-l", "-v"], 12.0)
        return code == 0 and any(line.rstrip().endswith("2") for line in output.replace("\x00", "").splitlines())

    @staticmethod
    def _stages(conversion, training, toolchains, models) -> dict[str, str]:
        def ready(snapshot, group):
            return bool(snapshot and snapshot.ready(group))
        def device_stage(device: str) -> str:
            status = toolchains.get(device, {})
            if status.get("state") == "unselected":
                return "unselected"
            if status.get("state") == "probe_failed":
                return "probe_failed"
            if status.get("state") in {"compatible", "first_conversion"}:
                return "compatible_pending"
            return "available" if status.get("ready") else "missing_toolchain"
        return {
            "PT 解析": "available" if ready(conversion, "pt") else "missing_dependency",
            "ONNX 解析/导出": "available" if ready(conversion, "onnx") else "missing_dependency",
            "训练": "available" if ready(training, "training") else "optional_unprepared",
            "训练分析": "available" if ready(training, "analysis") else "optional_unprepared",
            "自动标注": "available" if all(models.get(name, {}).get("usable") for name in ("grounding_dino", "sam2", "translation")) else "optional_unprepared",
            "MaixCAM 转换": device_stage("MaixCAM"),
            "MaixCAM2 转换": device_stage("MaixCAM2"),
        }

    def _issues_actions(self, selected, conversion, training, docker_running, docker_path, toolchains, stages):
        issues: list[EnvironmentIssue] = []
        actions: list[EnvironmentAction] = []
        if selected is None:
            issues.append(EnvironmentIssue("python_missing", "未找到 64 位 Python 3.10+", True, "choose_python"))
            actions.append(EnvironmentAction("choose_python", "选择 Python", "选择已有的 python.exe"))
        elif not selected.runtime_ready:
            issues.append(EnvironmentIssue("conversion_dependencies", selected.detail, True, "repair_conversion"))
            actions.append(EnvironmentAction("repair_conversion", "修复转换环境", "根据当前 Python 解析兼容 wheel"))
        if not docker_running:
            issues.append(EnvironmentIssue("docker_unavailable", "Docker Desktop 未运行；PT/ONNX 仍可使用", False, "open_environment"))
            actions.append(EnvironmentAction("open_environment", "打开环境向导", "检查 Docker、WSL2 和设备工具链"))
        system_drive = str(os.environ.get("SystemDrive", "C:")).rstrip("\\/").upper()
        data_drive = Path(self.layout.root).drive.upper()
        if data_drive and data_drive == system_drive:
            issues.append(EnvironmentIssue(
                "data_root_on_system_drive",
                "项目数据根位于系统盘；请在环境向导中选择非系统盘，以避免大文件写入 C 盘",
                True, "open_environment",
            ))
            actions.append(EnvironmentAction("open_environment", "迁移项目数据目录", "选择非系统盘的数据根目录"))
        docker_drive = Path(docker_path).drive.upper() if docker_path else ""
        if docker_drive and docker_drive == system_drive:
            issues.append(EnvironmentIssue(
                "docker_data_on_system_drive",
                "Docker 数据盘位于系统盘；工具链下载前请迁移 Docker disk image",
                True, "open_environment",
            ))
        for device, status in toolchains.items():
            if status.get("state") == "compatible":
                actions.append(EnvironmentAction(f"adopt_{device}", f"采用 {device} 工具链", status.get("detail", "")))
        for device, status in toolchains.items():
            if status.get("state") == "first_conversion" and not any(item.action_id == f"adopt_{device}" for item in actions):
                actions.append(EnvironmentAction(f"adopt_{device}", f"采用 {device} 工具链", status.get("detail", "")))
        return issues, actions
