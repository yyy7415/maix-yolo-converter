from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch
from ultralytics import YOLO


def preferred_export_device() -> str | int:
    return 0 if torch.cuda.is_available() else "cpu"


def _export(model_path: Path, width: int, height: int, device: str | int) -> Path:
    model = YOLO(str(model_path))
    return Path(
        model.export(
            format="onnx",
            imgsz=[height, width],
            dynamic=False,
            simplify=True,
            opset=17,
            device=device,
        )
    )


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) != 4:
        print("Usage: python -m maix_yolo_converter.export_ultralytics MODEL.pt WIDTH HEIGHT OUTPUT_DIR")
        return 2
    model_path = Path(argv[0]).resolve()
    width = int(argv[1])
    height = int(argv[2])
    output_dir = Path(argv[3]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{model_path.stem}.onnx"
    # Ultralytics exports beside the loaded PT file. Load an output-local copy so
    # the source model directory is never modified.
    with tempfile.TemporaryDirectory(prefix="ultralytics_export_", dir=output_dir) as temp_dir:
        staged_model = Path(temp_dir) / model_path.name
        shutil.copy2(model_path, staged_model)
        device = preferred_export_device()
        try:
            print(f"[导出设备] {'GPU 0' if device == 0 else 'CPU'}")
            exported = _export(staged_model, width, height, device)
            actual_device = "cuda:0" if device == 0 else "cpu"
        except Exception as exc:
            if device != 0:
                raise
            print(f"[导出设备] GPU 导出失败，将使用 CPU 重试：{exc}")
            for partial in Path(temp_dir).glob("*.onnx"):
                partial.unlink(missing_ok=True)
            exported = _export(staged_model, width, height, "cpu")
            actual_device = "cpu_fallback"
        if not exported.exists():
            raise RuntimeError(f"Ultralytics 未生成 ONNX：{exported}")
        shutil.move(str(exported), target)
        print(f"[EXPORT_DEVICE]={actual_device}")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
