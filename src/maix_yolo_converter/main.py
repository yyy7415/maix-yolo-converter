from __future__ import annotations

import os
import sys
from pathlib import Path

from .storage import ProjectStorageLayout, configure_runtime_environment


def main() -> int:
    project = Path(os.environ.get("MAIX_YOLO_PROJECT_ROOT") or Path.cwd())
    configure_runtime_environment(ProjectStorageLayout.from_project(project))
    try:
        from .ui import run_app
    except ModuleNotFoundError as exc:
        if exc.name == "PySide6":
            print("缺少 PySide6。请先执行：pip install -r requirements.txt")
            return 1
        raise
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
