from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..dependency_resolution import BINARY_PIP_FLAGS


ANNOTATION_MODULES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "Pillow": "PIL",
    "huggingface-hub": "huggingface_hub",
    "safetensors": "safetensors",
    "truststore": "truststore",
    "keyring": "keyring",
    "ctranslate2": "ctranslate2",
    "sentencepiece": "sentencepiece",
}


def check_annotation_dependencies(python_executable: str) -> dict[str, bool]:
    return dict(check_annotation_environment(python_executable)["packages"])


def check_annotation_environment(python_executable: str) -> dict[str, object]:
    if not Path(python_executable).exists():
        return {
            "packages": {package: False for package in ANNOTATION_MODULES},
            "torch_version": "", "transformers_version": "", "safetensors_version": "",
            "safe_loading": True,
        }
    code = (
        "import importlib.util,importlib,json; "
        f"mods={list(ANNOTATION_MODULES.values())!r}; "
        "found={m: bool(importlib.util.find_spec(m)) for m in mods}; "
        "ver=lambda m: getattr(importlib.import_module(m),'__version__','') if found.get(m) else ''; "
        "print(json.dumps({'found':found,'torch_version':ver('torch'),"
        "'transformers_version':ver('transformers'),'safetensors_version':ver('safetensors')}))"
    )
    try:
        process = subprocess.run(
            [python_executable, "-c", code], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
        )
        result = json.loads(process.stdout) if process.returncode == 0 else {}
        found = result.get("found") or {}
        return {
            "packages": {package: bool(found.get(module)) for package, module in ANNOTATION_MODULES.items()},
            "torch_version": str(result.get("torch_version") or ""),
            "transformers_version": str(result.get("transformers_version") or ""),
            "safetensors_version": str(result.get("safetensors_version") or ""),
            "safe_loading": True,
        }
    except Exception:
        return {
            "packages": {package: False for package in ANNOTATION_MODULES},
            "torch_version": "", "transformers_version": "", "safetensors_version": "",
            "safe_loading": True,
        }


def annotation_install_args() -> list[str]:
    return [
        "-m", "pip", "install", *BINARY_PIP_FLAGS, "torch>=2.7.1", "torchvision>=0.22.1", "transformers>=4.45", "Pillow>=11.3",
        "huggingface-hub>=0.25", "safetensors>=0.4", "truststore>=0.10", "keyring>=25",
        "ctranslate2>=4.0,<5", "sentencepiece>=0.2,<0.3",
    ]
