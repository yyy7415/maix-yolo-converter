from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .config import Device, YoloType
from .onnx_utils import NodeInfo, OnnxInfo

OutputScheme = Literal["方案一", "方案二"]


@dataclass(frozen=True)
class RecommendationResult:
    output_names: list[str]
    matched_nodes: list[int]
    reason: str
    scheme: str = ""
    expected_count: int = 0
    warning: str = ""
    roles: list[str] | None = None

    @property
    def output_text(self) -> str:
        return ",".join(self.output_names)


def _blob(node: NodeInfo) -> str:
    return " ".join([node.name, *node.outputs]).lower()


def _single_output(node: NodeInfo) -> str | None:
    return node.outputs[0] if len(node.outputs) == 1 and node.outputs[0] else None


def _incomplete(yolo_type: YoloType, scheme: str, expected: int, found: int) -> RecommendationResult:
    warning = f"官方{scheme}需要 {expected} 个节点，当前仅匹配到 {found} 个；请确认模型为检测模型并手动选择节点"
    return RecommendationResult([], [], f"{yolo_type} {scheme}匹配不完整", scheme, expected, warning)


def _head_prefix(node: NodeInfo, marker: str) -> str:
    text = node.name or (_single_output(node) or "")
    return text.split(marker, 1)[0] if marker in text else ""


def _recommend_dfl_model(
    info: OnnxInfo,
    yolo_type: YoloType,
    device: Device,
    scheme: OutputScheme | None = None,
) -> RecommendationResult:
    nodes = info.nodes
    selected_scheme: OutputScheme = scheme or ("方案二" if device == "MaixCAM" else "方案一")
    dfl_nodes = [n for n in nodes if n.op_type.lower() == "conv" and "/dfl/conv/conv" in _blob(n)]
    if not dfl_nodes:
        expected = 2 if selected_scheme == "方案二" else 3
        return _incomplete(yolo_type, selected_scheme, expected, 0)

    # Keep all selected nodes under the same Detect head (usually /model.22 or /model.23).
    dfl = dfl_nodes[-1]
    prefix = _head_prefix(dfl, "/dfl/")
    if selected_scheme == "方案二":
        if device != "MaixCAM":
            return _incomplete(yolo_type, "方案二", 2, 0)
        sigmoid_nodes = [
            n for n in nodes
            if n.op_type.lower() == "sigmoid"
            and n.name == f"{prefix}/Sigmoid"
            and _single_output(n)
        ]
        chosen = [dfl, *sigmoid_nodes]
        outputs = [_single_output(n) for n in chosen]
        if len(chosen) != 2 or any(not name for name in outputs):
            return _incomplete(yolo_type, "方案二", 2, len([name for name in outputs if name]))
        return RecommendationResult(
            [str(name) for name in outputs], [n.index for n in chosen],
            f"{yolo_type} MaixCAM 官方方案二（DFL Conv + 分类 Sigmoid）", "方案二", 2,
            roles=["边框回归 / DFL", "分类置信度 / Sigmoid"],
        )

    normalized = [
        n for scale in range(3)
        for n in nodes
        if n.op_type.lower() == "concat"
        and n.name == f"/maix_scheme1/scale_{scale}/Concat"
        and _single_output(n)
    ]
    if len(normalized) == 3:
        return RecommendationResult(
            [str(_single_output(n)) for n in normalized], [n.index for n in normalized],
            f"{yolo_type} {device} 官方方案一（三尺度原始检测头）", "方案一", 3,
            roles=["小目标尺度输出", "中目标尺度输出", "大目标尺度输出"],
        )

    suffixes = ["Concat_1", "Concat_2", "Concat_3"] if yolo_type == "yolov8" else ["Concat", "Concat_1", "Concat_2"]
    chosen: list[NodeInfo] = []
    for suffix in suffixes:
        matches = [n for n in nodes if n.op_type.lower() == "concat" and n.name == f"{prefix}/{suffix}" and _single_output(n)]
        if len(matches) == 1:
            chosen.append(matches[0])
    if len(chosen) != 3:
        return _incomplete(yolo_type, "方案一", 3, len(chosen))
    return RecommendationResult(
        [str(_single_output(n)) for n in chosen], [n.index for n in chosen],
        f"{yolo_type} {device} 官方方案一（三尺度 Concat）", "方案一", 3,
        roles=["小目标尺度输出", "中目标尺度输出", "大目标尺度输出"],
    )


_YOLO26_END_RE = re.compile(
    r"/one2one_cv(?P<branch>[23])\.(?P<scale>[0-2])/one2one_cv(?P=branch)\.(?P=scale)\.2/Conv$",
    re.IGNORECASE,
)


def _recommend_yolo26(info: OnnxInfo, device: Device) -> RecommendationResult:
    found: dict[tuple[int, int], NodeInfo] = {}
    for node in info.nodes:
        if node.op_type.lower() != "conv" or not _single_output(node):
            continue
        match = _YOLO26_END_RE.search(node.name)
        if match:
            found[(int(match.group("branch")), int(match.group("scale")))] = node
    keys = [(branch, scale) for branch in (2, 3) for scale in range(3)]
    if any(key not in found for key in keys):
        return _incomplete("yolo26", "one2one 六节点方案", 6, len(found))
    chosen = [found[key] for key in keys]
    return RecommendationResult(
        [str(_single_output(n)) for n in chosen], [n.index for n in chosen],
        f"YOLO26 {device} 官方 one2one 六节点方案", "one2one 六节点方案", 6,
        roles=["边框回归 · 小尺度", "边框回归 · 中尺度", "边框回归 · 大尺度", "分类 · 小尺度", "分类 · 中尺度", "分类 · 大尺度"],
    )


def _recommend_yolov5(info: OnnxInfo) -> RecommendationResult:
    graph_outputs = [output.name for output in info.outputs if output.name]
    if len(graph_outputs) == 3:
        producers = {name: node.index for node in info.nodes for name in node.outputs}
        matched = [producers[name] for name in graph_outputs if name in producers]
        return RecommendationResult(graph_outputs, matched, "YOLOv5 使用三个 graph outputs", "graph outputs", 3, roles=["检测输出 · 小尺度", "检测输出 · 中尺度", "检测输出 · 大尺度"])

    detect_nodes: dict[int, NodeInfo] = {}
    pattern = re.compile(r"/(?:detect/)?m\.([0-2])/Conv$", re.IGNORECASE)
    for node in info.nodes:
        if node.op_type.lower() != "conv" or not _single_output(node):
            continue
        match = pattern.search(node.name)
        if match:
            detect_nodes[int(match.group(1))] = node
    if len(detect_nodes) == 3:
        chosen = [detect_nodes[index] for index in range(3)]
        return RecommendationResult(
            [str(_single_output(n)) for n in chosen], [n.index for n in chosen],
            "YOLOv5 Detect 三节点结构回退", "Detect Conv 回退", 3,
            "ONNX 没有三个正式 graph outputs，已按 Detect 末端 Conv 回退",
            ["检测输出 · 小尺度", "检测输出 · 中尺度", "检测输出 · 大尺度"],
        )
    return _incomplete("yolov5", "graph outputs/Detect 三节点方案", 3, max(len(graph_outputs), len(detect_nodes)))


def recommend_outputs(
    info: OnnxInfo,
    yolo_type: YoloType,
    device: Device,
    scheme: OutputScheme | None = None,
) -> RecommendationResult:
    if not info.nodes:
        return RecommendationResult([], [], "无节点信息，无法安全推荐", warning="请手动确认输出节点")
    if yolo_type == "yolo26":
        return _recommend_yolo26(info, device)
    if yolo_type == "yolov5":
        return _recommend_yolov5(info)
    if yolo_type in {"yolov8", "yolo11"}:
        return _recommend_dfl_model(info, yolo_type, device, scheme)
    return RecommendationResult([], [], "没有适用的检测模型推荐规则", warning="请手动确认输出节点")
