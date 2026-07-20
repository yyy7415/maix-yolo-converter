from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import AppSettings
from .environment_models import (
    DEEP_PROBE_MAX_AGE_SECONDS,
    DEEP_PROBE_PROTOCOL_VERSION,
    DeepProbePolicy,
    DeepProbeRequest,
    DeepProbeResult,
    EnvironmentSnapshot,
)
from .environment_service import EnvironmentProbeService
from .storage import ProjectStorageLayout


Launcher = Callable[[Path, Path, Path, float], tuple[int, str]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _default_launcher(executable: Path, request: Path, output: Path, timeout: float) -> tuple[int, str]:
    try:
        process = subprocess.run(
            [str(executable), "--deep-probe", "--request", str(request), "--output", str(output)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return process.returncode, (process.stderr or process.stdout).strip()
    except subprocess.TimeoutExpired:
        return -2, "深度检测等待超时"
    except OSError as exc:
        return -1, str(exc)


class DeepProbeValidationError(RuntimeError):
    pass


class DeepEnvironmentProbeService:
    """Coordinates the optional elevated helper and merges its read-only result."""

    def __init__(
        self,
        layout: ProjectStorageLayout,
        settings: AppSettings,
        *,
        launcher: Launcher = _default_launcher,
        launcher_path: str | Path | None = None,
    ) -> None:
        self.layout = layout
        self.settings = settings
        self.launcher = launcher
        configured = launcher_path or os.environ.get("MAIX_YOLO_LAUNCHER")
        self.launcher_path = Path(configured) if configured else layout.project_root / "MaixYoloConverter.exe"

    @property
    def request_root(self) -> Path:
        return self.layout.config / "deep_probe"

    def probe(
        self,
        quick_snapshot: EnvironmentSnapshot,
        policy: DeepProbePolicy | None = None,
    ) -> EnvironmentSnapshot:
        policy = policy or DeepProbePolicy()
        if not policy.request_elevation:
            return replace(
                quick_snapshot,
                deep_probe_status="denied",
                privilege={"requested": False, "elevated": False, "result": "disabled_by_policy"},
            )
        self.request_root.mkdir(parents=True, exist_ok=True)
        output_path = self.request_root / f"deep_probe_{quick_snapshot.probe_id}.json"
        request = DeepProbeRequest.create(self.layout.project_root, self.layout.root, output_path)
        request_path = self.request_root / f"request_{request.request_id}.json"
        self._assert_managed_path(request_path)
        self._assert_managed_path(output_path)
        self._atomic_json(request_path, request.to_dict())
        code, detail = self.launcher(self.launcher_path, request_path, output_path, policy.timeout_seconds)
        if code in {5, 1223}:
            result = DeepProbeResult(
                request.request_id, request.nonce, DEEP_PROBE_PROTOCOL_VERSION,
                "denied", request.created_at, _utc_now(), uac_result="denied", error=detail,
            )
        elif code != 0:
            result = DeepProbeResult(
                request.request_id, request.nonce, DEEP_PROBE_PROTOCOL_VERSION,
                "failed", request.created_at, _utc_now(), uac_result="failed", error=detail,
            )
        else:
            try:
                result = self._load_and_validate(request, output_path)
            except DeepProbeValidationError as exc:
                result = DeepProbeResult(
                    request.request_id, request.nonce, DEEP_PROBE_PROTOCOL_VERSION,
                    "failed", request.created_at, _utc_now(), uac_result="invalid_result", error=str(exc),
                )
        if result.status != "available" or not output_path.is_file():
            self._atomic_json(output_path, result.to_dict())
        merged = self.merge(quick_snapshot, result, output_path)
        EnvironmentProbeService(self.layout, self.settings)._persist(merged)
        self._update_settings(merged, output_path)
        return merged

    def merge(self, quick: EnvironmentSnapshot, result: DeepProbeResult, report_path: Path) -> EnvironmentSnapshot:
        docker, windows, gpu, permissions = self._normalize(result)
        docker = {**dict(quick.docker), **docker}
        windows = {**dict(quick.system), **windows}
        status = result.status if result.status in {"available", "denied", "failed"} else "failed"
        fingerprint = hashlib.sha256(
            json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        deep = result.to_dict()
        deep.update({"report_path": str(report_path), "fingerprint": fingerprint})
        return replace(
            quick,
            probe_mode="deep" if status == "available" else "quick",
            deep_probe=deep,
            deep_probe_status=status,
            privilege={
                "requested": True,
                "elevated": result.elevated,
                "result": result.uac_result or status,
            },
            docker_diagnostics=docker,
            windows_capabilities=windows,
            gpu_diagnostics=gpu,
        )

    def _load_and_validate(self, request: DeepProbeRequest, output_path: Path) -> DeepProbeResult:
        self._assert_managed_path(output_path)
        try:
            raw = json.loads(output_path.read_text(encoding="utf-8"))
            result = DeepProbeResult.from_dict(raw)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise DeepProbeValidationError(f"深度检测结果损坏：{exc}") from exc
        if result.protocol_version != DEEP_PROBE_PROTOCOL_VERSION:
            raise DeepProbeValidationError("深度检测协议版本不兼容")
        if result.request_id != request.request_id or result.nonce != request.nonce:
            raise DeepProbeValidationError("深度检测请求标识或 nonce 不匹配")
        try:
            age = abs((datetime.now(timezone.utc) - _parse_time(result.completed_at)).total_seconds())
        except ValueError as exc:
            raise DeepProbeValidationError("深度检测完成时间无效") from exc
        if age > DEEP_PROBE_MAX_AGE_SECONDS:
            raise DeepProbeValidationError("深度检测结果已过期")
        return result

    def _assert_managed_path(self, path: Path) -> None:
        root = self.layout.root.resolve()
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise DeepProbeValidationError("深度检测文件必须位于项目数据根内") from exc
        parent = resolved.parent
        if parent.exists() and parent.is_symlink():
            raise DeepProbeValidationError("深度检测目录不能是符号链接")

    @staticmethod
    def _atomic_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    def _update_settings(self, snapshot: EnvironmentSnapshot, report_path: Path) -> None:
        self.settings.deep_probe_last_at = snapshot.deep_probe.get("completed_at", "")
        self.settings.deep_probe_status = snapshot.deep_probe_status
        self.settings.deep_probe_report_path = str(report_path)
        self.settings.deep_probe_helper_version = str(snapshot.deep_probe.get("helper_version") or "")
        self.settings.deep_probe_privilege_result = dict(snapshot.privilege)
        self.settings.deep_probe_fingerprint = str(snapshot.deep_probe.get("fingerprint") or "")

    @staticmethod
    def _normalize(result: DeepProbeResult) -> tuple[dict, dict, dict, dict]:
        docker = dict(result.docker)
        windows = dict(result.windows)
        gpu = dict(result.gpu)
        permissions = dict(result.permissions)
        for item in result.evidence:
            text = item.stdout.strip()
            if item.command == "docker_version":
                docker.setdefault("version", text)
                docker.setdefault("engine_available", item.return_code == 0)
            elif item.command == "docker_info":
                docker.setdefault("info", text)
                try:
                    parsed = json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    parsed = {}
                if isinstance(parsed, dict):
                    for source, target in (
                        ("ServerVersion", "server_version"), ("DockerRootDir", "engine_root"),
                        ("Driver", "storage_driver"), ("OperatingSystem", "operating_system"),
                        ("Architecture", "architecture"), ("KernelVersion", "kernel_version"),
                        ("NCPU", "cpu_count"), ("MemTotal", "memory_bytes"),
                    ):
                        if source in parsed:
                            docker[target] = parsed[source]
            elif item.command == "docker_context":
                docker.setdefault("context", text)
            elif item.command == "docker_ps":
                docker.setdefault("containers", [
                    {"id": parts[0], "name": parts[1], "image": parts[2], "status": parts[3]}
                    for line in text.splitlines()
                    if len(parts := line.split("|", 3)) == 4
                ])
            elif item.command == "docker_images":
                docker.setdefault("images", [
                    {"id": parts[0], "name": parts[1], "size": parts[2]}
                    for line in text.splitlines()
                    if len(parts := line.split("|", 2)) == 3
                ])
            elif item.command == "docker_system_df":
                docker.setdefault("disk_usage", text)
            elif item.command == "docker_service":
                docker.setdefault("service", text)
            elif item.command == "wsl_status":
                windows.setdefault("wsl_status", text)
            elif item.command == "wsl_list":
                windows.setdefault("wsl_distributions", text)
            elif item.command.startswith("windows_feature_"):
                windows[item.command.removeprefix("windows_feature_")] = text
            elif item.command == "system_virtualization":
                windows.setdefault("virtualization", text)
            elif item.command == "nvidia_smi":
                gpu.setdefault("nvidia_smi", text)
                gpu.setdefault("driver_available", item.return_code == 0)
            elif item.command.startswith("docker_inspect_"):
                parts = text.split("|", 5)
                if len(parts) == 6:
                    inspection = {"id": parts[0], "name": parts[1], "image": parts[2]}
                    for key, raw in (("mounts", parts[3]), ("state", parts[4]), ("device_requests", parts[5])):
                        try:
                            inspection[key] = json.loads(raw)
                        except (json.JSONDecodeError, TypeError):
                            inspection[key] = raw
                    docker.setdefault("container_inspections", []).append(inspection)
                else:
                    docker.setdefault("container_inspections", []).append(text)
        permissions.update(result.permissions)
        return docker, windows, gpu, permissions
