from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .inspect_pt_model import RESULT_PREFIX
from .pt_utils import PtInfo
from .runtime_modules import probe_python_modules


PT_REPAIRABLE_MODULES = frozenset({"torch", "torchvision", "ultralytics", "dill", "PIL", "yaml"})


@dataclass(frozen=True)
class PtInspectionFailure:
    message: str
    python_executable: str
    python_version: str = ""
    missing_modules: tuple[str, ...] = ()
    repairable: bool = False
    error_kind: str = "load_failed"


class PtInspectionError(RuntimeError):
    def __init__(self, failure: PtInspectionFailure) -> None:
        self.failure = failure
        super().__init__(failure.message)


class PtInspectionService:
    def __init__(self, python_executable: str | Path, project_root: str | Path, timeout: float = 120.0) -> None:
        self.python_executable = Path(python_executable)
        self.project_root = Path(project_root).resolve()
        self.timeout = timeout

    def inspect(self, model_path: str | Path) -> PtInfo:
        model = Path(model_path)
        if not model.is_file():
            raise FileNotFoundError(f"PT 模型不存在：{model}")
        snapshot = probe_python_modules(self.python_executable, ("pt",))
        missing = tuple(item.import_name for item in snapshot.missing("pt"))
        if missing:
            labels = "、".join(missing)
            raise PtInspectionError(PtInspectionFailure(
                f"PT 解析环境依赖不完整：缺少 {labels}。"
                f"实际 Python：{snapshot.executable} {snapshot.version or ''}。"
                "请修复项目转换环境后重试。",
                snapshot.executable, snapshot.version, missing, True, "dependency_missing",
            ))
        env = os.environ.copy()
        source = str(self.project_root / "src")
        env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        command = [str(self.python_executable), "-m", "maix_yolo_converter.inspect_pt_model", str(model)]
        try:
            process = subprocess.run(
                command, cwd=str(self.project_root), env=env, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=self.timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise PtInspectionError(PtInspectionFailure(
                f"无法启动 PT 解析 Python：{exc}", snapshot.executable, snapshot.version,
                error_kind="process_failed",
            )) from exc
        payload = self._read_payload(process.stdout)
        if payload is None:
            detail = process.stderr.strip() or process.stdout.strip() or f"退出码 {process.returncode}"
            raise PtInspectionError(PtInspectionFailure(
                f"PT 解析子进程未返回有效结果：{detail}", snapshot.executable, snapshot.version,
                error_kind="protocol_error",
            ))
        if not payload.get("ok"):
            module = str(payload.get("missing_module") or "")
            repairable = module in PT_REPAIRABLE_MODULES
            suffix = "请修复项目转换环境后重试。" if repairable else "模型引用了未知自定义模块，应用不会自动安装它。"
            message = str(payload.get("message") or "PT 加载失败")
            if module:
                message = (
                    f"PT 加载缺少模块 {module}：{message}。实际 Python："
                    f"{snapshot.executable} {snapshot.version or ''}。{suffix}"
                )
            raise PtInspectionError(PtInspectionFailure(
                message, snapshot.executable, snapshot.version,
                (module,) if module else (), repairable,
                str(payload.get("error_kind") or "load_failed"),
            ))
        info = payload.get("info")
        if not isinstance(info, dict):
            raise PtInspectionError(PtInspectionFailure(
                "PT 解析结果缺少模型信息", snapshot.executable, snapshot.version,
                error_kind="protocol_error",
            ))
        return PtInfo.from_dict(info)

    @staticmethod
    def _read_payload(output: str) -> dict[str, object] | None:
        for line in reversed(output.splitlines()):
            if line.startswith(RESULT_PREFIX):
                try:
                    value = json.loads(line[len(RESULT_PREFIX):])
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, dict) else None
        return None
