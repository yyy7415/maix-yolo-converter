from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import tempfile
from pathlib import Path


def _image(path: Path, offset: int = 0) -> None:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (96, 96), (24, 28, 32))
    draw = ImageDraw.Draw(image)
    draw.rectangle((24 + offset, 24, 64 + offset, 64), fill=(230, 190, 32))
    image.save(path)
    image.close()


def _verify_grounding(model_path: Path, work: Path) -> str:
    from maix_yolo_converter.annotation.inference import GroundingDinoBackend
    from maix_yolo_converter.annotation.models import ClassSpec

    path = work / "grounding.png"
    _image(path)
    backend = GroundingDinoBackend(str(model_path), model_path.parent, hf_endpoint="")
    backend.detect(path, [ClassSpec("object", "an object")])
    return "离线加载和文本候选检测前向推理通过"


def _verify_sam2(model_path: Path, work: Path) -> str:
    from maix_yolo_converter.annotation.models import TrackSeed
    from maix_yolo_converter.annotation.sam2_backend import Sam2VideoBackend

    first, second = work / "sam2_0.png", work / "sam2_1.png"
    _image(first, 0); _image(second, 2)
    backend = Sam2VideoBackend(str(model_path), model_path.parent, hf_endpoint="", window_size=2)
    frames = backend.propagate((first, second), (TrackSeed(0, "verify", (24, 24, 64, 64)),))
    if not frames:
        raise RuntimeError("SAM2 未返回任何传播帧")
    return f"离线加载和两帧种子传播通过，共返回 {len(frames)} 帧"


def _verify_clip(model_path: Path, work: Path) -> str:
    from maix_yolo_converter.annotation.inference import ClipReferenceFilter
    from maix_yolo_converter.annotation.models import ClassSpec, Detection

    path = work / "clip.png"
    _image(path)
    class_spec = ClassSpec("object", "an object", reference_images=[str(path)])
    backend = ClipReferenceFilter(str(model_path), model_path.parent, hf_endpoint="")
    result = backend.filter(path, [Detection(class_spec.class_id, 20, 20, 70, 70, 0.9)], [class_spec])
    if result and result[0].similarity is not None and not math.isfinite(result[0].similarity):
        raise RuntimeError("CLIP 返回了非有限相似度")
    return "离线加载和图像特征提取通过"


def _verify_translation(model_path: Path, _work: Path) -> str:
    from maix_yolo_converter.annotation.translation import LocalCTranslate2Backend

    result = LocalCTranslate2Backend(model_path).translate("球")
    if not result.strip():
        raise RuntimeError("本地翻译结果为空")
    return f"CTranslate2 与 SentencePiece 加载通过：{result}"


def _release_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline annotation model smoke verifier")
    parser.add_argument("--component", choices=("grounding_dino", "sam2", "clip", "translation"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.model_path.exists():
        print(json.dumps({"error": f"模型路径不存在：{args.model_path}"}, ensure_ascii=False))
        return 2
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"verify-{args.component}-", dir=args.temp_dir))
    verifiers = {
        "grounding_dino": _verify_grounding,
        "sam2": _verify_sam2,
        "clip": _verify_clip,
        "translation": _verify_translation,
    }
    try:
        detail = verifiers[args.component](args.model_path, work)
        print(json.dumps({"component": args.component, "detail": detail}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"component": args.component, "error": str(exc)}, ensure_ascii=False))
        return 1
    finally:
        _release_cuda()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
