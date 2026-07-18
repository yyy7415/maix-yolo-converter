from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from typing import Callable

from .config import Device


CommandRunner = Callable[[list[str], float], tuple[int, str]]


@dataclass(frozen=True)
class ToolchainValidationResult:
    ready: bool
    detected_version: str = ""
    compatibility: str = "incompatible"
    detail: str = ""
    fingerprint: str = ""


def _default_runner(command: list[str], timeout: float) -> tuple[int, str]:
    try:
        process = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
        return process.returncode, (process.stdout or process.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, str(exc)


def _numeric_version(text: str) -> tuple[int, ...]:
    match = re.search(r"(?<!\d)(\d+(?:\.\d+){1,3})(?!\d)", text)
    return tuple(int(item) for item in match.group(1).split(".")) if match else ()


def _at_least(actual: tuple[int, ...], minimum: tuple[int, ...]) -> bool:
    length = max(len(actual), len(minimum))
    return actual + (0,) * (length - len(actual)) >= minimum + (0,) * (length - len(minimum))


def validate_toolchain_container(
    device: Device,
    container: str,
    image: str = "",
    runner: CommandRunner | None = None,
) -> ToolchainValidationResult:
    run = runner or _default_runner
    if device == "MaixCAM":
        checks = (
            "command -v model_transform.py && command -v run_calibration.py && command -v model_deploy.py",
            "model_transform.py --version 2>&1",
            "model_deploy.py --help 2>&1",
        )
        minimum = (1, 28, 1)
        required_tokens = ("processor", "cv181x")
        label = "tpu-mlir"
    else:
        checks = (
            "command -v pulsar2 || test -x /opt/pulsar2/pulsar2",
            "P=$(command -v pulsar2 || echo /opt/pulsar2/pulsar2); $P --version 2>&1",
            "P=$(command -v pulsar2 || echo /opt/pulsar2/pulsar2); $P build --help 2>&1",
        )
        minimum = (6, 0)
        required_tokens = ("target_hardware", "ax620e")
        label = "Pulsar2"
    outputs: list[str] = []
    for index, script in enumerate(checks):
        code, output = run(["docker", "exec", container, "sh", "-lc", script], 30.0)
        outputs.append(output)
        if code != 0:
            return ToolchainValidationResult(False, detail=output or f"能力检查 {index + 1} 失败")
    help_text = outputs[-1].casefold()
    missing_tokens = [token for token in required_tokens if token.casefold() not in help_text]
    if missing_tokens:
        return ToolchainValidationResult(False, detail="工具命令存在，但缺少参数：" + "、".join(missing_tokens))
    # tpuc_dev image tags and the tpu_mlir Python package use different
    # version axes (for example v3.2 vs 1.28.1), so never report the image tag
    # as the installed tpu_mlir version.
    actual_tuple = _numeric_version(outputs[1])
    if not actual_tuple and device == "MaixCAM2":
        actual_tuple = _numeric_version(image)
    if actual_tuple and not _at_least(actual_tuple, minimum):
        actual_text = ".".join(str(item) for item in actual_tuple)
        return ToolchainValidationResult(False, actual_text, detail=f"{label} {actual_text} 低于最低兼容版本")
    actual_text = ".".join(str(item) for item in actual_tuple) if actual_tuple else "版本未知"
    compatibility = "tested" if actual_tuple == minimum else "compatible"
    fingerprint_source = "\n".join((device, container, image, actual_text, *outputs))
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8", errors="replace")).hexdigest()
    detail = "已测试版本" if compatibility == "tested" else "能力验证通过，可复用现有版本"
    return ToolchainValidationResult(True, f"{label} {actual_text}", compatibility, detail, fingerprint)
