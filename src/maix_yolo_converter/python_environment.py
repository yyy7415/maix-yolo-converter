from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

from .setup_models import PythonCandidate, SetupCancellationToken, SetupProgress
from .storage import ProjectStorageLayout, runtime_environment
from .bootstrap import MINIMUM_PYTHON_VERSION, REQUIRED_MODULES, inspect_runtime


PYTHON_INSTALL_GUIDE = "https://www.python.org/downloads/windows/"


def _python_executable_in_venv(root: Path) -> Path:
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def inspect_python(path: str | Path, source: str = "manual", timeout: float = 8.0) -> PythonCandidate:
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        return PythonCandidate(candidate, source, detail="文件不存在")
    info = inspect_runtime(candidate)
    valid = bool(info.get("basic_valid"))
    ready = bool(info.get("runtime_ready"))
    missing = tuple(str(item) for item in info.get("missing_modules") or ())
    detail = "运行依赖完整" if ready else ("缺少：" + "、".join(missing) if valid else str(info.get("error") or "仅支持 64 位 Python 3.11 及以上版本"))
    return PythonCandidate(
        Path(str(info.get("python") or candidate)), source, str(info.get("version") or ""),
        int(info.get("bits") or 0), valid, detail, ready, missing,
        str(info.get("torch_version") or ""), bool(info.get("cuda_available")),
        tuple(str(item) for item in info.get("cuda_devices") or ()),
    )


def _parse_py_launcher_paths(output: str) -> list[Path]:
    paths: list[Path] = []
    for line in output.splitlines():
        match = re.search(r"([A-Za-z]:\\.*?python(?:w)?\.exe)\s*$", line, re.IGNORECASE)
        if match:
            paths.append(Path(match.group(1)))
    return paths


def _py_launcher_paths(py_launcher: str) -> list[Path]:
    try:
        proc = subprocess.run(
            [py_launcher, "-0p"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=8,
        )
        if proc.returncode == 0:
            return _parse_py_launcher_paths(proc.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def discover_python_candidates(
    layout: ProjectStorageLayout,
    saved_path: str = "",
    environ: dict[str, str] | None = None,
) -> list[PythonCandidate]:
    env = environ or os.environ
    raw: list[tuple[Path, str]] = []
    if saved_path:
        raw.append((Path(saved_path), "已保存路径"))
    if env.get("MAIX_YOLO_PYTHON"):
        raw.append((Path(env["MAIX_YOLO_PYTHON"]), "MAIX_YOLO_PYTHON"))
    raw.append((_python_executable_in_venv(layout.converter_env), "项目转换环境"))
    if os.name == "nt":
        registry = Path.home() / ".conda" / "environments.txt"
        if registry.is_file():
            try:
                for root in registry.read_text(encoding="utf-8", errors="replace").splitlines():
                    if root.strip():
                        raw.append((Path(root.strip()) / "python.exe", "Conda environments.txt"))
            except OSError:
                pass
    py_launcher = shutil.which("py")
    if py_launcher:
        raw.extend((path, "py launcher") for path in _py_launcher_paths(py_launcher))
    for name in ("python", "python3", f"python{MINIMUM_PYTHON_VERSION[0]}.{MINIMUM_PYTHON_VERSION[1]}"):
        if found := shutil.which(name):
            raw.append((Path(found), "PATH"))
    conda = shutil.which("conda")
    if conda:
        try:
            proc = subprocess.run(
                [conda, "env", "list", "--json"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=12,
            )
            if proc.returncode == 0:
                for root in json.loads(proc.stdout).get("envs", []):
                    raw.append((Path(root) / ("python.exe" if os.name == "nt" else "bin/python"), "Conda"))
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass
    seen: set[str] = set()
    results: list[PythonCandidate] = []
    for path, source in raw:
        key = os.path.normcase(str(path.resolve() if path.exists() else path.absolute()))
        if key in seen:
            continue
        seen.add(key)
        inspected = inspect_python(path, source)
        if inspected.path.is_file() or source in {"已保存路径", "MAIX_YOLO_PYTHON", "项目转换环境"}:
            results.append(inspected)
    return results


class PythonEnvironmentService:
    """Creates the CPU conversion environment without touching the selected CUDA environment."""

    REQUIRED_MODULES = REQUIRED_MODULES

    def __init__(self, layout: ProjectStorageLayout, project_root: Path | None = None) -> None:
        self.layout = layout
        self.project_root = (project_root or layout.project_root).resolve()

    @property
    def python_path(self) -> Path:
        return _python_executable_in_venv(self.layout.converter_env)

    def is_ready(self, python_path: str | Path | None = None) -> bool:
        inspected = inspect_python(python_path or self.python_path, "转换环境")
        return inspected.runtime_ready

    def create(
        self,
        base_python: str | Path,
        token: SetupCancellationToken,
        progress: Callable[[SetupProgress], None] | None = None,
        log: Callable[[str], None] | None = None,
        requirements: Path | None = None,
    ) -> Path:
        progress = progress or (lambda _item: None)
        log = log or (lambda _line: None)
        checked = inspect_python(base_python, "基础 Python")
        if not checked.valid:
            raise RuntimeError(f"基础 Python 不可用：{checked.detail}")
        token.check()
        self.layout.ensure()
        progress(SetupProgress("python", "正在创建项目转换环境", current_item=str(self.layout.converter_env)))
        if not self.python_path.is_file():
            self._run([str(checked.path), "-m", "venv", str(self.layout.converter_env)], token, log)
        token.check()
        lock = requirements or self.project_root / "requirements-converter.lock"
        if not lock.is_file():
            raise RuntimeError(f"发行包缺少转换环境锁文件：{lock}")
        self._verify_lock(lock)
        progress(SetupProgress("python", "正在安装固定版本转换依赖", current_item=lock.name))
        env = os.environ.copy()
        env.update(runtime_environment(self.layout))
        self._run(
            [str(self.python_path), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(lock)],
            token, log, env,
        )
        if (self.project_root / "pyproject.toml").is_file():
            self._run(
                [str(self.python_path), "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "-e", str(self.project_root)],
                token, log, env,
            )
        if not self.is_ready():
            raise RuntimeError("转换环境已创建，但必要模块验证失败；请查看安装日志")
        return self.python_path

    @staticmethod
    def _verify_lock(lock: Path) -> str:
        sidecar = lock.with_name(lock.name + ".sha256")
        if not sidecar.is_file():
            raise RuntimeError(f"发行包缺少依赖锁文件校验值：{sidecar}")
        expected = sidecar.read_text(encoding="utf-8").strip().split()[0].casefold()
        actual = hashlib.sha256(lock.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("转换环境依赖锁文件 SHA-256 校验失败")
        return actual

    @staticmethod
    def _run(
        command: list[str], token: SetupCancellationToken, log: Callable[[str], None],
        env: dict[str, str] | None = None,
    ) -> None:
        log("$ " + subprocess.list2cmdline(command))
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env=env,
        )
        assert proc.stdout is not None
        while True:
            if token.cancelled:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                token.check()
            line = proc.stdout.readline()
            if line:
                log(line.rstrip())
            if proc.poll() is not None:
                for tail in proc.stdout:
                    log(tail.rstrip())
                break
        if proc.returncode:
            raise RuntimeError(f"命令执行失败，退出码 {proc.returncode}：{subprocess.list2cmdline(command)}")
