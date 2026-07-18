from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import YoloType


@dataclass(frozen=True)
class PtInfo:
    path: Path
    names: list[str] = field(default_factory=list)
    nc: int | None = None
    stride: list[float] = field(default_factory=list)
    task: str = ""
    yolo_type: YoloType | None = None
    inference_reason: str = ""
    raw_keys: list[str] = field(default_factory=list)
    summary: dict[str, str] = field(default_factory=dict)

    @property
    def labels_text(self) -> str:
        return ", ".join(self.names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path), "names": list(self.names), "nc": self.nc,
            "stride": list(self.stride), "task": self.task, "yolo_type": self.yolo_type,
            "inference_reason": self.inference_reason, "raw_keys": list(self.raw_keys),
            "summary": dict(self.summary),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PtInfo":
        return cls(
            path=Path(str(value.get("path") or "")),
            names=[str(item) for item in value.get("names") or ()],
            nc=int(value["nc"]) if value.get("nc") is not None else None,
            stride=[float(item) for item in value.get("stride") or ()],
            task=str(value.get("task") or ""),
            yolo_type=value.get("yolo_type"),
            inference_reason=str(value.get("inference_reason") or ""),
            raw_keys=[str(item) for item in value.get("raw_keys") or ()],
            summary={str(key): str(item) for key, item in dict(value.get("summary") or {}).items()},
        )


def _normalize_names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]))
        return [str(v) for _, v in items]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return []


def _normalize_stride(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().flatten().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            try:
                out.append(float(item))
            except Exception:
                pass
        return out
    return []


def _flatten_strings(value: Any, limit: int = 4000) -> list[str]:
    """Collect non-path model-structure tokens from nested metadata.

    This intentionally avoids using the .pt filename or training path as a
    signal.  The resulting tokens are based on model/yaml/module structure.
    """
    out: list[str] = []

    def walk(v: Any) -> None:
        if len(out) >= limit:
            return
        if v is None:
            return
        if isinstance(v, dict):
            for key, item in v.items():
                out.append(str(key))
                walk(item)
            return
        if isinstance(v, (list, tuple, set)):
            for item in v:
                walk(item)
            return
        if isinstance(v, (str, int, float, bool)):
            out.append(str(v))

    walk(value)
    return out[:limit]


def _module_type_names(model: Any, limit: int = 512) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    def add(obj: Any) -> None:
        if obj is None or len(names) >= limit:
            return
        cls = type(obj)
        name = cls.__name__
        module = cls.__module__
        token = f"{module}.{name}"
        if token not in seen:
            seen.add(token)
            names.append(token)

    add(model)
    modules = _safe_getattr(model, "modules")
    if callable(modules):
        try:
            for module in modules():
                add(module)
                if len(names) >= limit:
                    break
        except Exception:
            pass
    direct = _safe_getattr(model, "model")
    if isinstance(direct, (list, tuple)):
        for module in direct:
            add(module)
            if len(names) >= limit:
                break
    return names


def _detect_head_metadata(model: Any) -> dict[str, Any]:
    data: dict[str, Any] = {}
    modules = _safe_getattr(model, "modules")
    if not callable(modules):
        return data
    try:
        iterable = modules()
    except Exception:
        return data
    for module in iterable:
        class_name = type(module).__name__
        lower = class_name.lower()
        if "detect" not in lower:
            continue
        data.setdefault("detect.class_name", class_name)
        for attr in ("anchors", "nc", "no", "stride"):
            value = _safe_getattr(module, attr)
            if value is not None:
                data.setdefault(f"detect.{attr}", value)
        if "one2one" in lower or lower == "v10detect":
            data.setdefault("detect.one2one", True)
    return data


def infer_yolo_type_from_model(model: Any | None, metadata: dict[str, Any] | None = None) -> tuple[YoloType | None, str]:
    """Infer YOLO family from checkpoint/model structure, not filename/path."""
    metadata = metadata or {}
    model_tokens: list[str] = []
    if model is not None:
        model_tokens.extend(_module_type_names(model))
        yaml_value = _safe_getattr(model, "yaml")
        if yaml_value is not None:
            model_tokens.extend(_flatten_strings(yaml_value))

    for key in ("model.class_module", "model.class_name", "model.module_types", "yaml", "model_yaml", "cfg", "detect.class_name"):
        if key in metadata:
            model_tokens.extend(_flatten_strings(metadata[key]))
    if metadata.get("detect.one2one"):
        model_tokens.append("one2one")
    if metadata.get("detect.anchors") is not None:
        model_tokens.append("anchors")

    text = " ".join(model_tokens).lower()
    has = lambda needle: needle.lower() in text

    if any(has(x) for x in ("one2one", "v10detect", "one2one_cv2", "one2one_cv3")):
        return "yolo26", "结构包含 one2one/v10Detect 检测头特征"
    if any(has(x) for x in ("c3k2", "c2psa")):
        return "yolo11", "结构包含 C3k2/C2PSA 等 YOLO11 特征模块"
    if has("c2f"):
        return "yolov8", "结构包含 Ultralytics DetectionModel/C2f 特征模块"
    if any(has(x) for x in ("focus", "c3", "anchors")) and has("detect"):
        return "yolov5", "结构包含 C3/Focus/anchors 与 Detect 检测头特征"
    if any(has(x) for x in ("focus", "c3", "anchors")):
        return "yolov5", "结构包含 C3/Focus/anchors 等 YOLOv5 特征"
    return None, ""


def infer_yolo_type(path: str | Path, metadata: dict[str, Any] | None = None) -> YoloType | None:
    """Backward-compatible wrapper; path is ignored by design.

    PT type inference must be based on checkpoint/model structure instead of
    the file name or directory path.
    """
    yolo_type, _ = infer_yolo_type_from_model(None, metadata or {})
    return yolo_type


def _safe_getattr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return None


def _extract_from_model(model: Any) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key in ("names", "nc", "stride", "task", "yaml", "model_name"):
        value = _safe_getattr(model, key)
        if value is not None:
            data[key] = value
    data["model.class_module"] = type(model).__module__
    data["model.class_name"] = type(model).__name__
    module_types = _module_type_names(model)
    if module_types:
        data["model.module_types"] = module_types
    data.update(_detect_head_metadata(model))
    args = _safe_getattr(model, "args")
    if isinstance(args, dict):
        data.update({f"args.{k}": v for k, v in args.items() if k in {"task", "model"}})
    return data


def _extract_metadata(checkpoint: Any) -> tuple[dict[str, Any], list[str]]:
    metadata: dict[str, Any] = {}
    raw_keys: list[str] = []
    if isinstance(checkpoint, dict):
        raw_keys = sorted(str(k) for k in checkpoint.keys())
        for key in ("names", "nc", "stride", "task", "yaml", "model_yaml", "cfg"):
            if key in checkpoint:
                metadata[key] = checkpoint[key]
        train_args = checkpoint.get("train_args")
        if isinstance(train_args, dict):
            for k, v in train_args.items():
                if k in {"task", "model"}:
                    metadata[f"train_args.{k}"] = v
        for model_key in ("model", "ema"):
            model = checkpoint.get(model_key)
            if model is not None:
                for k, v in _extract_from_model(model).items():
                    metadata.setdefault(k, v)
    else:
        metadata.update(_extract_from_model(checkpoint))
        raw_keys = [type(checkpoint).__name__]
    return metadata, raw_keys


def parse_pt(path: str | Path, map_location: str = "cpu") -> PtInfo:
    p = Path(path)
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("解析 .pt 需要当前 Python 环境安装 torch") from exc

    try:
        try:
            checkpoint = torch.load(str(p), map_location=map_location, weights_only=False)
        except TypeError:
            checkpoint = torch.load(str(p), map_location=map_location)
    except Exception as exc:
        raise RuntimeError(f"PT 加载失败：{exc}") from exc

    metadata, raw_keys = _extract_metadata(checkpoint)
    names = _normalize_names(metadata.get("names"))
    nc = metadata.get("nc")
    if nc is None and names:
        nc = len(names)
    try:
        nc = int(nc) if nc is not None else None
    except Exception:
        nc = None
    stride = _normalize_stride(metadata.get("stride"))
    task = str(metadata.get("task") or metadata.get("args.task") or "")
    model_obj = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    if model_obj is None and isinstance(checkpoint, dict):
        model_obj = checkpoint.get("ema")
    yolo_type, inference_reason = infer_yolo_type_from_model(model_obj, metadata)
    summary = {
        k: str(v)[:300]
        for k, v in metadata.items()
        if k not in {"names", "stride"}
    }
    return PtInfo(path=p, names=names, nc=nc, stride=stride, task=task, yolo_type=yolo_type, inference_reason=inference_reason, raw_keys=raw_keys, summary=summary)
