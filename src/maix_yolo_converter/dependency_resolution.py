from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


BINARY_PIP_FLAGS = ("--disable-pip-version-check", "--only-binary=:all:", "--prefer-binary")


@dataclass(frozen=True)
class DependencyResolutionRequest:
    python_executable: Path
    packages: tuple[str, ...] = ()
    requirements_file: Path | None = None
    upgrade_pip: bool = False


@dataclass(frozen=True)
class ResolvedEnvironmentManifest:
    path: Path
    sha256: str
    packages: tuple[str, ...]


class DependencyResolutionService:
    """Shared wheel-only dependency resolver and environment manifest writer."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root

    @staticmethod
    def build_binary_install_command(request: DependencyResolutionRequest) -> list[str]:
        return build_binary_install_command(request)

    @staticmethod
    def collect_installed_packages(python_executable: str | Path) -> tuple[str, ...]:
        return collect_installed_packages(python_executable)

    def write_resolved_environment_manifest(
        self, python_executable: str | Path, template_sha256: str, packages: Iterable[str]
    ) -> ResolvedEnvironmentManifest:
        return write_resolved_environment_manifest(self.data_root, python_executable, template_sha256, packages)


def build_binary_install_command(request: DependencyResolutionRequest) -> list[str]:
    if bool(request.packages) == (request.requirements_file is not None):
        raise ValueError("必须且只能提供 packages 或 requirements_file")
    command = [str(request.python_executable), "-m", "pip", "install", *BINARY_PIP_FLAGS]
    if request.upgrade_pip:
        command.extend(("--upgrade", "pip"))
    if request.requirements_file is not None:
        command.extend(("-r", str(request.requirements_file)))
    else:
        command.extend(request.packages)
    return command


def collect_installed_packages(python_executable: str | Path) -> tuple[str, ...]:
    process = subprocess.run(
        [str(python_executable), "-m", "pip", "freeze", "--all"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or "无法读取已安装依赖")
    return tuple(line.strip() for line in process.stdout.splitlines() if line.strip())


def write_resolved_environment_manifest(
    data_root: Path,
    python_executable: str | Path,
    template_sha256: str,
    packages: Iterable[str],
) -> ResolvedEnvironmentManifest:
    setup_root = data_root / "history" / "setup"
    setup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    path = setup_root / f"resolved_environment_{stamp}.json"
    runtime = _runtime_metadata(python_executable)
    payload = {
        "schema_version": 1,
        "resolution_mode": "dynamic-wheel",
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "python_executable": str(Path(python_executable).resolve()),
        "python_version": runtime.get("version", ""),
        "architecture_bits": runtime.get("bits", 0),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "template_sha256": template_sha256,
        "packages": list(packages),
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ResolvedEnvironmentManifest(path, digest, tuple(payload["packages"]))


def _runtime_metadata(python_executable: str | Path) -> dict[str, object]:
    code = "import json,struct,sys; print(json.dumps({'version': '.'.join(map(str, sys.version_info[:3])), 'bits': struct.calcsize('P') * 8}))"
    try:
        process = subprocess.run(
            [str(python_executable), "-c", code], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=15,
        )
        if process.returncode == 0:
            return json.loads(process.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, IndexError):
        pass
    return {}
