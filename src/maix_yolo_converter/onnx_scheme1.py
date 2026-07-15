from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import onnx
from onnx import helper


_HEAD_CONV_RE = re.compile(
    r"^(?P<prefix>/model\.\d+)/cv(?P<branch>[23])\.(?P<scale>[0-2])/"
    r"cv(?P=branch)\.(?P=scale)\.2/Conv$"
)


@dataclass(frozen=True)
class Scheme1OnnxResult:
    path: Path
    output_names: list[str]
    created: bool


def prepare_three_scale_scheme1_onnx(source: Path, target: Path) -> Scheme1OnnxResult | None:
    model = onnx.load(str(source))
    branches: dict[tuple[int, int], str] = {}
    for node in model.graph.node:
        match = _HEAD_CONV_RE.match(node.name)
        if match and len(node.output) == 1:
            branches[(int(match.group("branch")), int(match.group("scale")))] = node.output[0]
    required = [(branch, scale) for scale in range(3) for branch in (2, 3)]
    if any(key not in branches for key in required):
        return None

    output_names = [f"/maix_scheme1/scale_{scale}/Concat_output_0" for scale in range(3)]
    existing_outputs = {output for node in model.graph.node for output in node.output}
    created = False
    for scale, output_name in enumerate(output_names):
        if output_name in existing_outputs:
            continue
        model.graph.node.append(helper.make_node(
            "Concat",
            inputs=[branches[(2, scale)], branches[(3, scale)]],
            outputs=[output_name],
            name=f"/maix_scheme1/scale_{scale}/Concat",
            axis=1,
        ))
        created = True

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    onnx.save(model, str(temp))
    temp.replace(target)
    return Scheme1OnnxResult(target, output_names, created)
