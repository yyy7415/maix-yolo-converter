from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Device, YoloType


@dataclass(frozen=True)
class MudSpec:
    device: Device
    yolo_type: YoloType
    model_file: str
    labels: list[str]
    mean: str
    scale: str
    anchors: str = ""
    task_type: str = "detector"
    input_type: str = "rgb"
    model_vnpu_file: str = ""


def parse_labels(text: str) -> list[str]:
    normalized = text.replace("\r", "\n")
    parts: list[str] = []
    for line in normalized.split("\n"):
        for item in line.split(","):
            label = item.strip()
            if label:
                parts.append(label)
    return parts


def labels_to_text(labels: list[str]) -> str:
    return ", ".join(labels)


def generate_mud(spec: MudSpec) -> str:
    labels = labels_to_text(spec.labels)
    if spec.device == "MaixCAM":
        lines = [
            "[basic]",
            "type = cvimodel",
            f"model = {spec.model_file}",
            "",
            "[extra]",
            f"model_type = {spec.yolo_type}",
            f"input_type = {spec.input_type}",
            f"mean = {spec.mean}",
            f"scale = {spec.scale}",
        ]
        if spec.yolo_type == "yolov5" and spec.anchors:
            lines.append(f"anchors = {spec.anchors}")
        lines.append(f"labels = {labels}")
        return "\n".join(lines) + "\n"

    lines = [
        "[basic]",
        "type = axmodel",
        f"model_npu = {spec.model_file}",
    ]
    if spec.model_vnpu_file:
        lines.append(f"model_vnpu = {spec.model_vnpu_file}")
    lines += [
        "",
        "[extra]",
        f"model_type = {spec.yolo_type}",
        f"type={spec.task_type}",
        f"input_type = {spec.input_type}",
        "input_cache = true",
        "output_cache = true",
        "input_cache_flush = false",
        "output_cache_inval = true",
    ]
    if spec.yolo_type == "yolov5" and spec.anchors:
        lines.append(f"anchors = {spec.anchors}")
    lines.append(f"labels = {labels}")
    return "\n".join(lines) + "\n"


def write_mud(path: Path, spec: MudSpec) -> None:
    path.write_text(generate_mud(spec), encoding="utf-8")
