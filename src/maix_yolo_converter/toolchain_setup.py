from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Callable, Iterable

from .config import AppSettings, Device, save_settings
from .environment_probe import EnvironmentProbe
from .setup_models import (
    EnvironmentSnapshot,
    SetupCancellationToken,
    SetupCancelled,
    SetupPlan,
    SetupPlanItem,
    SetupProgress,
    SetupResult,
    ToolchainManifest,
    ToolchainStatus,
)
from .storage import ProjectStorageLayout
from .python_compat import PYTHON_REQUIREMENT_LABEL
from .toolchain_validation import validate_toolchain_container
from .toolchain_discovery import ToolchainDiscoveryService
from .env_utils import docker_container, list_docker_images, start_docker_container


class ToolchainManifestRegistry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        raw = path.read_bytes() if path else files("maix_yolo_converter.resources").joinpath("toolchains.json").read_bytes()
        self.manifest_hash = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        self._items: dict[Device, ToolchainManifest] = {}
        for name, item in data["toolchains"].items():
            device: Device = name
            self._items[device] = ToolchainManifest(
                device=device,
                version=item["version"], image=item["image"], image_digest=item.get("image_digest", ""),
                configured_image=item["configured_image"], container_name=item["container_name"],
                mount_target=item["mount_target"], download_bytes=int(item["download_bytes"]),
                expanded_bytes=int(item["expanded_bytes"]), minimum_free_bytes=int(item["minimum_free_bytes"]),
                official_guide=item["official_guide"], sources=tuple(item.get("sources", ())),
                offline_filename=item.get("offline_filename", ""), offline_sha256=item.get("offline_sha256", ""),
                sha256_url=item.get("sha256_url", ""), validation_commands=tuple(item.get("validation_commands", ())),
            )

    def get(self, device: Device) -> ToolchainManifest:
        return self._items[device]

    def all(self) -> tuple[ToolchainManifest, ...]:
        return tuple(self._items.values())


def _drive(path: str | Path) -> str:
    return Path(path).drive.rstrip("\\/").upper()


def _format_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


class ToolchainSetupService:
    def __init__(
        self,
        layout: ProjectStorageLayout,
        settings: AppSettings,
        registry: ToolchainManifestRegistry | None = None,
        settings_path: Path | None = None,
    ) -> None:
        self.layout = layout
        self.settings = settings
        self.registry = registry or ToolchainManifestRegistry()
        self.settings_path = settings_path
        self._active_process: subprocess.Popen[str] | None = None

    def build_plan(self, selected: Iterable[Device], snapshot: EnvironmentSnapshot) -> SetupPlan:
        devices = tuple(dict.fromkeys(selected))
        blockers: list[str] = []
        if not devices:
            blockers.append("请选择 MaixCAM、MaixCAM2 或两者")
        if snapshot.python is None:
            blockers.append(f"请先安装或选择 {PYTHON_REQUIREMENT_LABEL}")
        if not snapshot.conversion_environment_ready:
            blockers.append("请先创建或修复项目转换环境")
        if not snapshot.docker_installed:
            blockers.append("请先按官方教程安装 Docker Desktop 和 WSL2")
        elif not snapshot.docker_running:
            blockers.append("请先启动 Docker Desktop")
        if _drive(self.layout.root) and _drive(self.layout.root) == snapshot.system_drive:
            blockers.append(f"数据根位于系统盘 {snapshot.system_drive}，请改到非系统盘")
        if snapshot.docker_data_path and _drive(snapshot.docker_data_path) == snapshot.system_drive:
            blockers.append(f"Docker disk image 位于系统盘 {snapshot.system_drive}，请先在 Docker Desktop 中迁移")
        items: list[SetupPlanItem] = []
        total_download = 0
        required = 0
        for device in devices:
            manifest = self.registry.get(device)
            current = snapshot.toolchains.get(device)
            if current and current.ready:
                item = SetupPlanItem(device, "reuse", f"复用已验证容器 {current.container}", 0, 0, current.container)
            elif current and current.state == "compatible" and current.container:
                if current.mount_safe:
                    item = SetupPlanItem(
                        device, "reuse", f"采用兼容容器 {current.container}（{current.version}）",
                        0, 0, current.container, current.container, current.image,
                    )
                else:
                    item = SetupPlanItem(
                        device, "create",
                        f"使用本地镜像 {current.image} 创建安全的应用专用容器（不下载、不修改原容器）",
                        0, 0, manifest.container_name, current.container, current.image,
                    )
            else:
                configured_name = str(self.settings.toolchain_containers.get(device) or manifest.container_name)
                existing = docker_container(configured_name)
                local_image = ""
                if existing is not None and not existing.running:
                    item = SetupPlanItem(
                        device, "reuse", f"自动启动已采用的停止容器 {configured_name}",
                        0, 0, configured_name, source_image=existing.image,
                    )
                else:
                    local_image = self._local_image_for_device(device)
                    if existing is not None and existing.running:
                        local_image = ""
                if existing is None and local_image:
                    item = SetupPlanItem(
                        device, "create", f"使用本地镜像 {local_image} 创建并启动应用专用容器（不下载）",
                        0, 0, manifest.container_name, source_image=local_image,
                    )
                elif (existing is None or existing.running) and not local_image:
                    action = "pull" if device == "MaixCAM" else "download"
                    item = SetupPlanItem(
                        device, action, f"准备已测试版本 {manifest.version}（已有更高兼容版本可验证复用）",
                        manifest.download_bytes, manifest.expanded_bytes, manifest.container_name,
                    )
                    total_download += manifest.download_bytes
                    required += manifest.minimum_free_bytes
            items.append(item)
        available = snapshot.docker_data_free_bytes
        if available is not None and required > available:
            blockers.append(f"Docker 数据盘空间不足：至少需要 {required} 字节，可用 {available} 字节")
        return SetupPlan(devices, tuple(items), total_download, required, self.layout.root, snapshot.docker_data_path, tuple(blockers))

    def _local_image_for_device(self, device: Device) -> str:
        recorded = str((self.settings.toolchain_validations.get(device) or {}).get("image") or "")
        images = list_docker_images()
        if recorded and recorded in images:
            return recorded
        tokens = ("pulsar2",) if device == "MaixCAM2" else ("tpuc_dev", "tpu_mlir")
        matches = [item for item in images if any(token in item.casefold() for token in tokens)]
        def version_key(value: str) -> tuple[int, ...]:
            return tuple(int(part) for part in re.findall(r"\d+", value.rpartition(":")[2])) or (0,)
        return sorted(matches, key=version_key, reverse=True)[0] if matches else ""

    def find_compatible_containers(self, device: Device) -> tuple[ToolchainStatus, ...]:
        try:
            proc = subprocess.run(
                ["docker", "ps", "-a", "--format", "{{.Names}}|{{.Image}}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12,
            )
        except (OSError, subprocess.SubprocessError):
            return ()
        statuses: list[ToolchainStatus] = []
        for line in proc.stdout.splitlines() if proc.returncode == 0 else ():
            name, _, image = line.partition("|")
            status = self.validate_container(device, name.strip(), image.strip())
            if status.ready:
                statuses.append(status)
        return tuple(statuses)

    def validate_container(self, device: Device, container: str, image: str = "") -> ToolchainStatus:
        existing = docker_container(container)
        if existing is not None and not existing.running:
            started, detail = start_docker_container(container)
            if not started:
                raise RuntimeError(f"容器 {container} 自动启动失败：{detail}")
        result = validate_toolchain_container(
            device, container, image,
            runner=lambda command, timeout: self._run_capture(command, timeout=timeout),
        )
        return ToolchainStatus(
            device, result.ready, "docker", result.detected_version, container, image,
            result.detail, result.compatibility,
            time.strftime("%Y-%m-%dT%H:%M:%S%z") if result.ready else "", result.fingerprint,
            result.capability_state, False, "", result.evidence, result.executable,
        )

    def adopt_container(self, device: Device, container: str, image: str = "") -> ToolchainStatus:
        report = ToolchainDiscoveryService(self.layout, self.settings).discover(device)
        if report.candidate and report.candidate.container == container:
            status = ToolchainDiscoveryService(self.layout, self.settings).to_status(report)
            validation = report.candidate.validation
            status = replace(
                status, ready=validation.ready, state=validation.capability_state,
                detail=validation.detail,
                validated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z") if validation.ready else "",
            )
        else:
            status = self.validate_container(device, container, image)
        if not status.ready:
            raise RuntimeError(f"容器 {container} 不具备 {device} 所需工具：{status.detail}")
        if not status.mount_safe:
            raise RuntimeError(
                f"容器 {container} 的工作区挂载不符合应用数据目录策略：{status.mount_detail or '缺少安全挂载'}。"
                "请使用本地镜像创建应用专用容器。"
            )
        self.settings.toolchain_containers[device] = container
        self.settings.toolchain_versions[device] = status.version
        validations = dict(self.settings.toolchain_validations)
        validations[device] = {
            "container": container, "image": status.image, "version": status.version,
            "compatibility": status.compatibility, "validated_at": status.validated_at,
            "fingerprint": status.fingerprint, "capability_state": status.state,
            "mount_safe": status.mount_safe, "mount_detail": status.mount_detail,
            "evidence": list(status.evidence), "executable": status.executable,
        }
        self.settings.toolchain_validations = validations
        if device == "MaixCAM":
            self.settings.maixcam_docker_container = container
            self.settings.maixcam_backend = "docker"
        else:
            self.settings.maixcam2_docker_container = container
            self.settings.maixcam2_backend = "docker"
            if status.executable:
                self.settings.maixcam2_docker_pulsar2_cmd = status.executable
        return status

    def prepare(
        self,
        plan: SetupPlan,
        token: SetupCancellationToken,
        progress: Callable[[SetupProgress], None] | None = None,
        log: Callable[[str], None] | None = None,
        offline_packages: dict[Device, Path] | None = None,
    ) -> SetupResult:
        progress = progress or (lambda _item: None)
        log = log or (lambda _line: None)
        offline_packages = offline_packages or {}
        if plan.blockers:
            return SetupResult(False, (), {}, error="；".join(plan.blockers))
        self.layout.ensure()
        log_path = self.layout.history / "setup" / f"setup_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def emit_log(line: str) -> None:
            log(line)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(line.rstrip() + "\n")

        statuses: dict[Device, ToolchainStatus] = {}
        created: list[str] = []
        try:
            for item in plan.items:
                token.check()
                if item.action == "reuse":
                    statuses[item.device] = self.adopt_container(item.device, item.container, item.source_image)
                    progress(SetupProgress("verify", f"已复用 {item.container}", item.device))
                    continue
                manifest = self.registry.get(item.device)
                progress(SetupProgress("docker", f"正在准备 {manifest.version}", item.device))
                package = offline_packages.get(item.device)
                if item.action == "create":
                    self._create_from_local_image(item, manifest, token, emit_log, created)
                elif item.device == "MaixCAM":
                    self._prepare_maixcam(manifest, token, progress, emit_log, package, created)
                else:
                    self._prepare_maixcam2(manifest, token, progress, emit_log, package, created)
                status = self.validate_container(item.device, manifest.container_name)
                if not status.ready:
                    raise RuntimeError(f"{item.device} 工具链验证失败：{status.detail}")
                statuses[item.device] = self.adopt_container(item.device, manifest.container_name, item.source_image or manifest.image)
                progress(SetupProgress("verify", f"{item.device} 命令级验证通过", item.device))
            prepared = tuple(item.device for item in plan.items)
            self.settings.prepared_devices = list(dict.fromkeys([*self.settings.prepared_devices, *prepared]))
            self.settings.toolchain_manifest_hash = self.registry.manifest_hash
            self.settings.toolchain_versions.update({device: statuses[device].version for device in prepared})
            self.settings.environment_setup_completed = True
            setup_state = dict(self.settings.setup_state)
            setup_state.update({
                "status": "ready",
                "prepared_devices": list(prepared),
                "manifest_sha256": self.registry.manifest_hash,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
            self.settings.setup_state = setup_state
            if self.settings_path is not None:
                save_settings(self.settings, self.settings_path)
            progress(SetupProgress("complete", "环境与所选工具链已就绪"))
            return SetupResult(True, prepared, statuses, log_path)
        except SetupCancelled:
            self._remove_created_containers(created, emit_log)
            return SetupResult(False, (), statuses, log_path, cancelled=True, error="用户已取消")
        except Exception as exc:
            self._remove_created_containers(created, emit_log)
            emit_log("ERROR: " + str(exc))
            return SetupResult(False, (), statuses, log_path, error=str(exc))
        finally:
            self._active_process = None

    def _create_from_local_image(
        self, item: SetupPlanItem, manifest: ToolchainManifest, token: SetupCancellationToken,
        log: Callable[[str], None], created: list[str],
    ) -> None:
        if not item.source_image or not self._image_exists(item.source_image):
            raise RuntimeError(f"本地镜像不存在：{item.source_image or '未记录'}")
        self._replace_incomplete_container(manifest.container_name, created, token, log)
        mount_name = "tpu_mlir" if item.device == "MaixCAM" else "pulsar2"
        mount = self.layout.docker_workspace / mount_name
        mount.mkdir(parents=True, exist_ok=True)
        self._run([
            "docker", "create", "--name", manifest.container_name,
            "--mount", f"type=bind,source={mount},target={manifest.mount_target}",
            item.source_image, "bash", "-lc", "sleep infinity",
        ], token, log)
        created.append(manifest.container_name)
        self._run(["docker", "start", manifest.container_name], token, log)

    def _prepare_maixcam(
        self, manifest: ToolchainManifest, token: SetupCancellationToken,
        progress: Callable[[SetupProgress], None], log: Callable[[str], None],
        offline: Path | None, created: list[str],
    ) -> None:
        if offline:
            self._verify_offline(offline, manifest)
            self._run(["docker", "load", "-i", str(offline)], token, log)
        elif not self._image_exists(manifest.image):
            progress(SetupProgress("download", f"正在拉取 {manifest.image}", "MaixCAM", total_bytes=manifest.download_bytes))
            self._run(["docker", "pull", manifest.image], token, log)
        self._verify_image_digest(manifest)
        self._replace_incomplete_container(manifest.container_name, created, token, log)
        mount = self.layout.docker_workspace / "tpu_mlir"
        mount.mkdir(parents=True, exist_ok=True)
        self._run([
            "docker", "create", "--name", manifest.container_name,
            "--mount", f"type=bind,source={mount},target={manifest.mount_target}",
            manifest.image, "bash", "-lc", "sleep infinity",
        ], token, log)
        created.append(manifest.container_name)
        self._run(["docker", "start", manifest.container_name], token, log)
        progress(SetupProgress("docker", "正在固定 tpu_mlir==1.28.1", "MaixCAM"))
        self._run([
            "docker", "exec", manifest.container_name, "bash", "-lc",
            "python3 -m pip install --disable-pip-version-check 'tpu_mlir==1.28.1'",
        ], token, log)

    def _prepare_maixcam2(
        self, manifest: ToolchainManifest, token: SetupCancellationToken,
        progress: Callable[[SetupProgress], None], log: Callable[[str], None],
        offline: Path | None, created: list[str],
    ) -> None:
        package = offline
        if not self._image_exists(manifest.image):
            if package is None:
                package = self.layout.downloads / manifest.offline_filename
                expected = self._expected_sha256(manifest)
                self._download_with_resume(manifest.sources, package, expected, token, progress, log, "MaixCAM2")
            self._verify_offline(package, manifest, self._expected_sha256(manifest, package))
            self._run(["docker", "load", "-i", str(package)], token, log)
        self._replace_incomplete_container(manifest.container_name, created, token, log)
        mount = self.layout.docker_workspace / "pulsar2"
        mount.mkdir(parents=True, exist_ok=True)
        self._run([
            "docker", "create", "--name", manifest.container_name,
            "--mount", f"type=bind,source={mount},target={manifest.mount_target}",
            manifest.image, "bash", "-lc", "sleep infinity",
        ], token, log)
        created.append(manifest.container_name)
        self._run(["docker", "start", manifest.container_name], token, log)

    def _replace_incomplete_container(
        self, name: str, created: list[str], token: SetupCancellationToken, log: Callable[[str], None],
    ) -> None:
        code, labels = self._run_capture(["docker", "inspect", name, "--format", "{{json .Config.Labels}}"])
        if code != 0:
            return
        if name not in created:
            raise RuntimeError(f"容器名已被占用：{name}。请采用现有工具链或在设置中更换应用容器名")
        self._run(["docker", "rm", "-f", name], token, log)

    @staticmethod
    def _image_exists(image: str) -> bool:
        return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0

    def _verify_image_digest(self, manifest: ToolchainManifest) -> None:
        if not manifest.image_digest:
            return
        code, output = self._run_capture(["docker", "image", "inspect", manifest.image, "--format", "{{json .RepoDigests}}"])
        if code != 0 or manifest.image_digest not in output:
            raise RuntimeError(f"Docker 镜像 digest 校验失败：{manifest.image}")

    def _expected_sha256(self, manifest: ToolchainManifest, local: Path | None = None) -> str:
        if manifest.offline_sha256:
            return manifest.offline_sha256.casefold()
        if local:
            sidecar = local.with_name(local.name + ".sha256")
            if sidecar.is_file():
                return sidecar.read_text(encoding="utf-8").strip().split()[0].casefold()
        if manifest.sha256_url:
            try:
                with urllib.request.urlopen(manifest.sha256_url, timeout=30) as response:
                    value = response.read(4096).decode("utf-8").strip().split()[0].casefold()
                if len(value) == 64:
                    return value
            except (OSError, urllib.error.URLError):
                pass
        raise RuntimeError("官方离线包缺少可验证的 SHA-256；拒绝导入。请同时选择官方 .sha256 文件")

    def _verify_offline(self, path: Path, manifest: ToolchainManifest, expected: str | None = None) -> None:
        if not path.is_file():
            raise RuntimeError(f"离线工具链包不存在：{path}")
        expected = expected or self._expected_sha256(manifest, path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest().casefold() != expected.casefold():
            raise RuntimeError(f"离线工具链包 SHA-256 校验失败：{path.name}")

    def _download_with_resume(
        self, sources: tuple[str, ...], target: Path, expected_sha256: str,
        token: SetupCancellationToken, progress: Callable[[SetupProgress], None],
        log: Callable[[str], None], device: Device,
    ) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        last_error = ""
        for url in sources:
            token.check()
            offset = part.stat().st_size if part.is_file() else 0
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            try:
                log(f"下载：{url}")
                with urllib.request.urlopen(request, timeout=60) as response, part.open("ab" if offset else "wb") as stream:
                    total = offset + int(response.headers.get("Content-Length") or 0)
                    while True:
                        token.check()
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        stream.write(chunk)
                        offset += len(chunk)
                        progress(SetupProgress("download", f"正在下载 {device} 工具链", device, offset, total, target.name))
                os.replace(part, target)
                self._verify_offline(target, replace(self.registry.get(device), offline_sha256=expected_sha256), expected_sha256)
                return
            except SetupCancelled:
                raise
            except Exception as exc:
                last_error = str(exc)
                log(f"下载源失败：{last_error}")
        raise RuntimeError(f"所有官方下载源均失败：{last_error}")

    def _run(self, command: list[str], token: SetupCancellationToken, log: Callable[[str], None]) -> None:
        token.check()
        log("$ " + _format_command(command))
        self._active_process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
        )
        assert self._active_process.stdout is not None
        while True:
            if token.cancelled:
                self._active_process.terminate()
                try:
                    self._active_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._active_process.kill()
                token.check()
            line = self._active_process.stdout.readline()
            if line:
                log(line.rstrip())
            if self._active_process.poll() is not None:
                break
        if self._active_process.returncode:
            raise RuntimeError(f"命令失败，退出码 {self._active_process.returncode}：{_format_command(command)}")

    @staticmethod
    def _run_capture(command: list[str], timeout: float = 12.0) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            )
            return proc.returncode, (proc.stdout or proc.stderr).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            return -1, str(exc)

    @staticmethod
    def _remove_created_containers(names: list[str], log: Callable[[str], None]) -> None:
        for name in reversed(names):
            proc = subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
            log(f"清理本次未完成容器 {name}: {'OK' if proc.returncode == 0 else proc.stderr.strip()}")
