from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .dependency_resolution import BINARY_PIP_FLAGS

ANALYSIS_MODULES = {"numpy": "numpy", "matplotlib": "matplotlib", "Pillow": "PIL"}


def check_analysis_dependencies(python_executable: str) -> dict[str, bool]:
    if not Path(python_executable).exists():
        return {package: False for package in ANALYSIS_MODULES}
    code = (
        "import importlib.util,json; "
        f"mods={list(ANALYSIS_MODULES.values())!r}; "
        "print(json.dumps({m: bool(importlib.util.find_spec(m)) for m in mods}))"
    )
    try:
        proc = subprocess.run([python_executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        found = json.loads(proc.stdout) if proc.returncode == 0 else {}
        return {package: bool(found.get(module)) for package, module in ANALYSIS_MODULES.items()}
    except Exception:
        return {package: False for package in ANALYSIS_MODULES}


def analysis_install_args() -> list[str]:
    return ["-m", "pip", "install", *BINARY_PIP_FLAGS, "numpy>=2.1.3", "matplotlib>=3.8", "Pillow>=11.3"]
