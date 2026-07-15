from __future__ import annotations

from typing import Any

from .config import YoloType
from .onnx_utils import OnnxInfo, TensorInfo


def infer_yolo_type_from_text(text: str) -> YoloType | None:
    t = text.lower()
    if "yolo26" in t or "one2one_cv2" in t or "one2one_cv3" in t:
        return "yolo26"
    if "yolo11" in t or "yolo-11" in t:
        return "yolo11"
    if "yolov8" in t or "yolo8" in t:
        return "yolov8"
    if "yolov5" in t or "yolo5" in t or "detect" in t and ("m.0" in t or "m.1" in t or "m.2" in t):
        return "yolov5"
    return None


def _onnx_structure_text(info: OnnxInfo) -> str:
    parts: list[str] = [info.producer_name]
    parts.extend(info.candidate_output_names)
    for node in info.nodes:
        parts.extend([node.name, node.op_type])
        parts.extend(node.inputs[:4])
        parts.extend(node.outputs[:4])
    return " ".join(p for p in parts if p).lower()


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _rank3_dims(tensor: TensorInfo) -> tuple[int | None, int | None, int | None] | None:
    if len(tensor.shape) != 3:
        return None
    return (_as_int(tensor.shape[0]), _as_int(tensor.shape[1]), _as_int(tensor.shape[2]))


def _looks_like_yolov8_output(outputs: list[TensorInfo]) -> bool:
    for output in outputs:
        dims = _rank3_dims(output)
        if not dims:
            continue
        _, channels, grids = dims
        if channels and grids and 4 < channels < grids:
            return True
    return False


def _looks_like_yolov5_output(outputs: list[TensorInfo]) -> bool:
    for output in outputs:
        dims = _rank3_dims(output)
        if not dims:
            continue
        _, grids, channels = dims
        if channels and grids and channels > 5 and grids > channels:
            return True
    return False


def infer_yolo_type_from_onnx_with_reason(info: OnnxInfo) -> tuple[YoloType | None, str]:
    """Infer YOLO family from ONNX graph structure, not file name/path."""
    text = _onnx_structure_text(info)
    explicit = infer_yolo_type_from_text(text)
    if explicit:
        return explicit, "节点名或输出名包含明确 YOLO 结构关键词"

    has_dfl = "dfl" in text or info.op_counts.get("Softmax", 0) >= 1
    has_cv2_cv3_head = ("cv2." in text or "/cv2" in text) and ("cv3." in text or "/cv3" in text)
    has_three_head_branches = all(f"cv2.{i}" in text for i in range(3)) and all(f"cv3.{i}" in text for i in range(3))
    has_yolov8_shape = _looks_like_yolov8_output(info.outputs)
    has_yolov5_shape = _looks_like_yolov5_output(info.outputs)

    if any(marker in text for marker in ("one2one", "v10detect", "one2one_cv2", "one2one_cv3")):
        return "yolo26", "ONNX 结构包含 one2one/v10Detect 检测头"
    if any(marker in text for marker in ("c3k2", "c2psa")):
        return "yolo11", "ONNX 结构包含 C3k2/C2PSA 等 YOLO11 特征"
    if has_dfl and has_cv2_cv3_head and (has_three_head_branches or has_yolov8_shape):
        return "yolov8", "ONNX 检测头包含 DFL + cv2/cv3 分支，输出形状符合 YOLOv8 类结构"
    if has_dfl and has_yolov8_shape:
        return "yolov8", "ONNX 包含 DFL/Softmax，且输出形状为 [N, 4+nc, grids]"
    if ("m.0" in text or "m.1" in text or "m.2" in text or "detect" in text) and has_yolov5_shape:
        return "yolov5", "ONNX 输出形状符合 YOLOv5 [N, grids, 5+nc] 结构"
    if not has_dfl and has_yolov5_shape and info.op_counts.get("Conv", 0) > 0:
        return "yolov5", "ONNX 无 DFL，输出形状更接近 YOLOv5 检测头"
    return None, ""


def infer_yolo_type_from_onnx(info: OnnxInfo) -> YoloType | None:
    return infer_yolo_type_from_onnx_with_reason(info)[0]
