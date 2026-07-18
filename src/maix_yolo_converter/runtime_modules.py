from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ModuleRequirement:
    distribution: str
    import_name: str
    label: str


@dataclass(frozen=True)
class ModuleStatus:
    requirement: ModuleRequirement
    available: bool
    version: str = ""


@dataclass(frozen=True)
class PythonModuleSnapshot:
    executable: str
    version: str
    architecture_bits: int
    groups: dict[str, tuple[ModuleStatus, ...]] = field(default_factory=dict)
    error: str = ""

    def missing(self, group: str) -> tuple[ModuleRequirement, ...]:
        return tuple(item.requirement for item in self.groups.get(group, ()) if not item.available)

    def ready(self, group: str) -> bool:
        items = self.groups.get(group, ())
        return bool(items) and all(item.available for item in items)


MODULE_GROUPS: dict[str, tuple[ModuleRequirement, ...]] = {
    "gui": (
        ModuleRequirement("PySide6", "PySide6", "GUI"),
        ModuleRequirement("PySide6", "PySide6.QtCharts", "训练曲线控件"),
        ModuleRequirement("PyYAML", "yaml", "YAML 配置"),
        ModuleRequirement("Jinja2", "jinja2", "命令模板"),
        ModuleRequirement("pydantic", "pydantic", "配置校验"),
    ),
    "onnx": (
        ModuleRequirement("onnx", "onnx", "ONNX 解析"),
        ModuleRequirement("numpy", "numpy", "数值数组"),
    ),
    "pt": (
        ModuleRequirement("numpy", "numpy", "数值数组"),
        ModuleRequirement("opencv-python", "cv2", "OpenCV 图像处理"),
        ModuleRequirement("torch", "torch", "PyTorch 权重加载"),
        ModuleRequirement("torchvision", "torchvision", "TorchVision 算子"),
        ModuleRequirement("ultralytics", "ultralytics", "Ultralytics 模型结构"),
        ModuleRequirement("dill", "dill", "Dill 序列化兼容"),
        ModuleRequirement("Pillow", "PIL", "图像处理"),
        ModuleRequirement("PyYAML", "yaml", "模型配置"),
    ),
    "training": (
        ModuleRequirement("numpy", "numpy", "数值数组"),
        ModuleRequirement("opencv-python", "cv2", "OpenCV 图像处理"),
        ModuleRequirement("torch", "torch", "PyTorch 训练"),
        ModuleRequirement("torchvision", "torchvision", "TorchVision 算子"),
        ModuleRequirement("ultralytics", "ultralytics", "Ultralytics 训练"),
        ModuleRequirement("PyYAML", "yaml", "数据集配置"),
        ModuleRequirement("dill", "dill", "Checkpoint 序列化兼容"),
        ModuleRequirement("Pillow", "PIL", "图像处理"),
    ),
    "analysis": (
        ModuleRequirement("numpy", "numpy", "数值分析"),
        ModuleRequirement("matplotlib", "matplotlib", "训练曲线"),
        ModuleRequirement("Pillow", "PIL", "图像预览"),
    ),
    "annotation": (
        ModuleRequirement("torch", "torch", "自动标注推理"),
        ModuleRequirement("torchvision", "torchvision", "视觉算子"),
        ModuleRequirement("transformers", "transformers", "模型加载"),
        ModuleRequirement("Pillow", "PIL", "图像处理"),
        ModuleRequirement("huggingface-hub", "huggingface_hub", "模型缓存"),
        ModuleRequirement("safetensors", "safetensors", "安全权重加载"),
        ModuleRequirement("truststore", "truststore", "证书存储"),
        ModuleRequirement("keyring", "keyring", "凭据存储"),
        ModuleRequirement("ctranslate2", "ctranslate2", "本地翻译"),
        ModuleRequirement("sentencepiece", "sentencepiece", "翻译分词"),
    ),
    "optional": (
        ModuleRequirement("netron", "netron", "Netron 模型查看"),
    ),
}


CONVERSION_GROUPS = ("gui", "onnx", "pt")


def requirements_for_groups(groups: Iterable[str]) -> tuple[ModuleRequirement, ...]:
    result: list[ModuleRequirement] = []
    seen: set[str] = set()
    for group in groups:
        for item in MODULE_GROUPS.get(group, ()):
            if item.import_name in seen:
                continue
            seen.add(item.import_name)
            result.append(item)
    return tuple(result)


def probe_python_modules(
    python_executable: str | Path,
    groups: Iterable[str] = MODULE_GROUPS,
    timeout: float = 30.0,
) -> PythonModuleSnapshot:
    selected = tuple(dict.fromkeys(groups))
    requirements = requirements_for_groups(selected)
    python_path = Path(python_executable)
    if not python_path.is_file():
        empty = {
            group: tuple(ModuleStatus(item, False) for item in MODULE_GROUPS.get(group, ()))
            for group in selected
        }
        return PythonModuleSnapshot(str(python_path), "", 0, empty, "Python 文件不存在")
    payload = [(item.distribution, item.import_name) for item in requirements]
    code = f"""
import importlib.metadata, importlib.util, json, struct, sys
requirements = {payload!r}
items = {{}}
for distribution, import_name in requirements:
    try:
        available = importlib.util.find_spec(import_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        available = False
    try:
        version = importlib.metadata.version(distribution) if available else ""
    except importlib.metadata.PackageNotFoundError:
        version = ""
    items[import_name] = {{"available": available, "version": version}}
print(json.dumps({{
    "executable": sys.executable,
    "version": ".".join(map(str, sys.version_info[:3])),
    "bits": struct.calcsize("P") * 8,
    "items": items,
}}, ensure_ascii=False))
"""
    try:
        process = subprocess.run(
            [str(python_path), "-c", code], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        if process.returncode != 0:
            raise RuntimeError(process.stderr.strip() or process.stdout.strip() or f"退出码 {process.returncode}")
        raw = json.loads(process.stdout.strip().splitlines()[-1])
        found = raw.get("items") or {}
        mapped = {
            group: tuple(
                ModuleStatus(
                    item,
                    bool((found.get(item.import_name) or {}).get("available")),
                    str((found.get(item.import_name) or {}).get("version") or ""),
                )
                for item in MODULE_GROUPS.get(group, ())
            )
            for group in selected
        }
        return PythonModuleSnapshot(
            str(raw.get("executable") or python_path), str(raw.get("version") or ""),
            int(raw.get("bits") or struct.calcsize("P") * 8), mapped,
        )
    except (OSError, subprocess.SubprocessError, RuntimeError, json.JSONDecodeError) as exc:
        empty = {
            group: tuple(ModuleStatus(item, False) for item in MODULE_GROUPS.get(group, ()))
            for group in selected
        }
        return PythonModuleSnapshot(str(python_path), "", 0, empty, str(exc))
