from __future__ import annotations

from dataclasses import dataclass

from .config import Device, YoloType
from .onnx_utils import OnnxInfo
from .recommender import RecommendationResult, recommend_outputs
from .yolo_infer import infer_yolo_type_from_onnx_with_reason


_DISPLAY_NAMES: dict[YoloType, str] = {
    "yolov5": "YOLOv5",
    "yolov8": "YOLOv8",
    "yolo11": "YOLO11",
    "yolo26": "YOLO26",
}


@dataclass(frozen=True)
class ModelCompatibilityResult:
    detected_yolo_type: YoloType | None
    detection_reason: str
    recommendation: RecommendationResult
    errors: tuple[str, ...] = ()
    notices: tuple[str, ...] = ()

    @property
    def compatible(self) -> bool:
        return not self.errors


def display_yolo_type(yolo_type: YoloType | None) -> str:
    return _DISPLAY_NAMES.get(yolo_type, str(yolo_type or "未知模型"))


def expected_output_count(yolo_type: YoloType, device: Device) -> int:
    if yolo_type == "yolo26":
        return 6
    if device == "MaixCAM2":
        return 3
    if yolo_type in {"yolov8", "yolo11"}:
        return 2
    return 3


def model_type_selection_errors(
    selected_yolo_type: YoloType,
    detected_yolo_type: YoloType | None,
    detection_reason: str = "",
) -> list[str]:
    if not detected_yolo_type or selected_yolo_type == detected_yolo_type:
        return []
    detail = f"（{detection_reason}）" if detection_reason else ""
    return [
        "模型类型不匹配："
        f"当前选择 {display_yolo_type(selected_yolo_type)}，"
        f"但模型结构识别为 {display_yolo_type(detected_yolo_type)}{detail}。"
        f"请改选 {display_yolo_type(detected_yolo_type)} 后重新推荐输出节点。"
    ]


def _split_outputs(output_names: str) -> list[str]:
    return [name.strip() for name in output_names.split(",") if name.strip()]


def validate_onnx_conversion(
    info: OnnxInfo,
    selected_yolo_type: YoloType,
    device: Device,
    output_names: str = "",
    output_names_source: str = "auto",
) -> ModelCompatibilityResult:
    detected, reason = infer_yolo_type_from_onnx_with_reason(info)
    recommendation_type = detected or selected_yolo_type
    recommendation = recommend_outputs(info, recommendation_type, device)
    errors = model_type_selection_errors(selected_yolo_type, detected, reason)
    notices: list[str] = []

    if detected:
        notices.append(
            f"模型结构识别为 {display_yolo_type(detected)}"
            + (f"：{reason}" if reason else "")
        )

    # MaixCAM2 does not have a safe generic graph-output fallback for known
    # YOLO decoders. Its MaixPy postprocessor expects a model-family-specific
    # output contract, so an incomplete recommendation must fail closed.
    if device == "MaixCAM2" and not errors:
        expected = expected_output_count(selected_yolo_type, device)
        if not recommendation.output_names or len(recommendation.output_names) != expected:
            errors.append(
                f"{display_yolo_type(selected_yolo_type)} 转换到 MaixCAM2 "
                f"必须使用官方 {expected} 输出节点方案，当前未完整匹配"
                + (f"（{recommendation.warning}）" if recommendation.warning else "。")
                + " 已阻止回退到 graph outputs/output0。"
            )
        else:
            recommended = list(recommendation.output_names)
            if len(set(recommended)) != len(recommended):
                errors.append("官方输出节点存在重复，已阻止转换。")
            selected = _split_outputs(output_names)
            if output_names_source == "manual" and selected and selected != recommended:
                errors.append(
                    "MaixCAM2 的手动 output_names 与当前模型的官方输出方案不一致。"
                    f"应按顺序使用：{','.join(recommended)}"
                )

    return ModelCompatibilityResult(
        detected_yolo_type=detected,
        detection_reason=reason,
        recommendation=recommendation,
        errors=tuple(errors),
        notices=tuple(notices),
    )


def validate_prepared_graph_outputs(
    info: OnnxInfo,
    yolo_type: YoloType,
    device: Device,
    selected_outputs: list[str],
) -> list[str]:
    if device != "MaixCAM2":
        return []
    graph_outputs = [item.name for item in info.outputs]
    expected = expected_output_count(yolo_type, device)
    errors: list[str] = []
    if len(selected_outputs) != expected:
        errors.append(
            f"{display_yolo_type(yolo_type)} 的 MaixCAM2 模型需要 {expected} 个输出，"
            f"当前选择了 {len(selected_outputs)} 个。"
        )
    if len(set(selected_outputs)) != len(selected_outputs):
        errors.append("所选输出节点包含重复项。")
    if graph_outputs != selected_outputs:
        errors.append(
            "ONNX 正式图输出与所选官方节点不一致："
            f"期望 {selected_outputs}，实际 {graph_outputs}。"
        )
    return errors
