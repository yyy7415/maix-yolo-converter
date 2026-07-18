from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pt_utils import parse_pt


RESULT_PREFIX = "MAIX_PT_RESULT="


def _missing_module(exc: BaseException) -> str:
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ModuleNotFoundError):
            return str(current.name or "")
        current = current.__cause__ or current.__context__
    return ""


def inspect(path: Path) -> dict[str, object]:
    try:
        info = parse_pt(path)
        return {"ok": True, "info": info.to_dict()}
    except Exception as exc:
        missing = _missing_module(exc)
        return {
            "ok": False,
            "error_kind": "missing_module" if missing else "load_failed",
            "missing_module": missing,
            "message": str(exc),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在选定 Python 环境中离线解析 YOLO PT 元信息")
    parser.add_argument("model", type=Path)
    args = parser.parse_args(argv)
    payload = inspect(args.model)
    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=False))
    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
