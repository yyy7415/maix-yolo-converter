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
    capability_state: str = "unsupported"
    evidence: tuple[str, ...] = ()
    executable: str = ""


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


def _explicitly_excludes_target(help_text: str, target: str) -> bool:
    """Reject only an explicit supported-target list that omits the target.

    Many Pulsar2 releases intentionally omit chip enumeration from ``--help``;
    absence alone is therefore not evidence of incompatibility.
    """
    if target in help_text:
        return False
    if not re.search(r"(?:supported|support|choices?|targets?|chips?)", help_text):
        return False
    return bool(re.search(r"\bax\d{3,4}\b|\bcv\d{3,4}\b", help_text))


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
            "model_transform.py --version 2>&1 || python3 -m pip show tpu_mlir 2>&1 || true",
            "model_deploy.py --help 2>&1",
        )
        minimum = (1, 28, 1)
        interface_tokens = ("processor",)
        target_token = "cv181x"
        label = "tpu-mlir"
    else:
        checks = (
            "P=$(command -v pulsar2 || true); "
            "for C in /opt/pulsar2/pulsar2 /opt/pulsar2/bin/pulsar2 /usr/local/bin/pulsar2; do "
            "test -n \"$P\" && break; test -x \"$C\" && P=$C; done; test -n \"$P\" && echo \"$P\"",
            "P=$(command -v pulsar2 || true); "
            "for C in /opt/pulsar2/pulsar2 /opt/pulsar2/bin/pulsar2 /usr/local/bin/pulsar2; do "
            "test -n \"$P\" && break; test -x \"$C\" && P=$C; done; "
            "($P --version 2>&1 || $P version 2>&1 || true)",
            "P=$(command -v pulsar2 || true); "
            "for C in /opt/pulsar2/pulsar2 /opt/pulsar2/bin/pulsar2 /usr/local/bin/pulsar2; do "
            "test -n \"$P\" && break; test -x \"$C\" && P=$C; done; $P build --help 2>&1",
        )
        minimum = (6, 0)
        interface_tokens = ("target_hardware",)
        target_token = "ax620e"
        label = "Pulsar2"
    # Pulsar2 images prepend their bundled virtualenv to PATH. A login shell
    # resets that image-provided PATH and makes the pulsar2 wrapper fall back to
    # the system Python, where dependencies such as google.protobuf are absent.
    shell_option = "-lc" if device == "MaixCAM" else "-c"
    outputs: list[str] = []
    for index, script in enumerate(checks):
        code, output = run(["docker", "exec", container, "sh", shell_option, script], 30.0)
        outputs.append(output)
        if code != 0:
            detail = output or f"能力检查 {index + 1} 失败"
            if device == "MaixCAM2" and (
                "ModuleNotFoundError" in detail or "ImportError" in detail
            ):
                detail = f"容器内 Pulsar2 Python 导入失败（使用 sh -c 保留镜像 PATH）：{detail}"
            return ToolchainValidationResult(
                False, detail=detail,
                evidence=tuple(outputs),
            )
    help_text = outputs[-1].casefold()
    missing_tokens = [token for token in interface_tokens if token.casefold() not in help_text]
    if missing_tokens:
        return ToolchainValidationResult(
            False, detail="工具命令存在，但缺少参数：" + "、".join(missing_tokens),
            evidence=tuple(outputs),
        )
    if _explicitly_excludes_target(help_text, target_token):
        return ToolchainValidationResult(
            False, detail=f"工具帮助明确未支持目标 {target_token}", evidence=tuple(outputs),
        )
    # tpuc_dev image tags and the tpu_mlir Python package use different
    # version axes (for example v3.2 vs 1.28.1), so never report the image tag
    # as the installed tpu_mlir version.
    actual_tuple = _numeric_version(outputs[1])
    if not actual_tuple and device == "MaixCAM2":
        actual_tuple = _numeric_version(image)
    if actual_tuple and not _at_least(actual_tuple, minimum):
        actual_text = ".".join(str(item) for item in actual_tuple)
        return ToolchainValidationResult(
            False, actual_text, detail=f"{label} {actual_text} 低于最低兼容版本",
            evidence=tuple(outputs),
        )
    actual_text = ".".join(str(item) for item in actual_tuple) if actual_tuple else "版本未知"
    target_verified = target_token in help_text
    compatibility = "tested" if actual_tuple == minimum and target_verified else "compatible"
    capability_state = "verified" if target_verified else "first_conversion"
    fingerprint_source = "\n".join((device, container, image, actual_text, *outputs))
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8", errors="replace")).hexdigest()
    if target_verified:
        detail = "已测试版本" if compatibility == "tested" else "目标能力验证通过，可复用现有版本"
    else:
        detail = f"命令接口兼容；帮助信息未枚举 {target_token}，首次转换时进行最终验证"
    executable = outputs[0].splitlines()[-1].strip() if outputs and outputs[0].strip() else ""
    return ToolchainValidationResult(
        True, f"{label} {actual_text}", compatibility, detail, fingerprint,
        capability_state, tuple(outputs), executable,
    )
