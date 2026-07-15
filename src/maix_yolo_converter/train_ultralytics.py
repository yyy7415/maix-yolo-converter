from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Ultralytics detection training in the selected Python environment.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", required=True, type=int)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--patience", required=True, type=int)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    return parser


def run_training(args: argparse.Namespace, yolo_factory: Callable | None = None):
    if yolo_factory is None:
        from ultralytics import YOLO

        yolo_factory = YOLO
    model_path = Path(args.model).expanduser()
    data_yaml = Path(args.data).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"训练模型不存在：{model_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml 不存在：{data_yaml}")
    model = yolo_factory(str(model_path.resolve()), task="detect")
    result = model.train(
        data=str(data_yaml.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(Path(args.project).expanduser().resolve()),
        name=args.name,
        exist_ok=True,
    )
    save_dir = getattr(result, "save_dir", None)
    if save_dir:
        print(f"[TRAIN_OUTPUT]={save_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        run_training(args)
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[训练失败] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
